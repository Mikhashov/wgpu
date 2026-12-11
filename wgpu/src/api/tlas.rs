use crate::{api::blas::TlasInstance, dispatch, util::Mutex};
use crate::{BindingResource, Label};
use alloc::vec::Vec;
#[cfg(wgpu_core)]
use core::ops::Deref;
use core::ops::{Index, IndexMut, Range};
use wgt::WasmNotSendSync;

/// Descriptor to create top level acceleration structures.
pub type CreateTlasDescriptor<'a> = wgt::CreateTlasDescriptor<Label<'a>>;
static_assertions::assert_impl_all!(CreateTlasDescriptor<'_>: Send, Sync);

#[derive(Debug, Clone)]
/// Top Level Acceleration Structure (TLAS).
///
/// A TLAS contains a series of [TLAS instances], which are a reference to
/// a BLAS and a transformation matrix placing the geometry in the world.
///
/// A TLAS also contains an extra set of TLAS instances in a device readable form, you cant interact
/// directly with these, instead you have to build the TLAS with [TLAS instances].
///
/// [TLAS instances]: TlasInstance
pub struct Tlas {
    pub(crate) inner: dispatch::DispatchTlas,
    pub(crate) instances: Vec<Option<TlasInstance>>,
    pub(crate) lowest_unmodified: u32,
    pub(crate) changes: Changes,
}

/// The instances of a [`Tlas`] changed since the last build it was passed
/// to: wgpu-core converts and uploads only those.
#[derive(Debug)]
pub(crate) struct Changes {
    /// Unique to the object: a clone has instances of its own.
    #[cfg(wgpu_core)]
    pub(crate) id: u64,
    /// Builds so far, the changed instances as marked (ranges in any order),
    /// and whether the next build is from scratch.
    state: Mutex<(u32, Vec<Range<u32>>, bool)>,
}

/// Ranges of changed instances kept apart; past it they become one range
/// from the first to the last of them.
const MAX_CHANGES: usize = 4096;

impl Changes {
    pub(crate) fn new() -> Self {
        #[cfg(wgpu_core)]
        static NEXT_ID: crate::cmp::AtomicU64 = crate::cmp::AtomicU64::new(1);
        Self {
            #[cfg(wgpu_core)]
            id: NEXT_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed),
            state: Mutex::new((0, Vec::new(), false)),
        }
    }

    fn mark(&self, range: Range<usize>) {
        let range = range.start as u32..range.end as u32;
        let mut state = self.state.lock();
        let changed = &mut state.1;
        if range.is_empty() || changed.last() == Some(&range) {
            return;
        }
        if changed.len() == MAX_CHANGES {
            let start = changed.iter().map(|range| range.start).min().unwrap();
            let end = changed.iter().map(|range| range.end).max().unwrap();
            changed.clear();
            changed.push(start..end);
        }
        changed.push(range);
    }

    /// The number of builds before this one, the instances changed since
    /// the last (ranges in ascending order that do not overlap) and whether
    /// to build from scratch; none count as changed after it.
    #[cfg_attr(not(wgpu_core), expect(dead_code))]
    pub(crate) fn take(&self) -> (u32, Vec<Range<u32>>, bool) {
        let mut state = self.state.lock();
        let seq = state.0;
        state.0 = seq.wrapping_add(1);
        let rebuild = core::mem::take(&mut state.2);
        let mut marked = core::mem::take(&mut state.1);
        marked.sort_unstable_by_key(|range| range.start);
        let mut changed: Vec<Range<u32>> = Vec::with_capacity(marked.len());
        for range in marked {
            match changed.last_mut() {
                Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
                _ => changed.push(range),
            }
        }
        (seq, changed, rebuild)
    }
}

impl Clone for Changes {
    /// Nothing was built from the clone yet: its first build takes every instance.
    fn clone(&self) -> Self {
        Self::new()
    }
}
static_assertions::assert_impl_all!(Tlas: WasmNotSendSync);

crate::cmp::impl_eq_ord_hash_proxy!(Tlas => .inner);

impl Tlas {
    /// Get the [`wgpu_hal`] acceleration structure from this `Tlas`.
    ///
    /// Find the Api struct corresponding to the active backend in [`wgpu_hal::api`],
    /// and pass that struct to the to the `A` type parameter.
    ///
    /// Returns a guard that dereferences to the type of the hal backend
    /// which implements [`A::AccelerationStructure`].
    ///
    /// # Types
    ///
    /// The returned type depends on the backend:
    ///
    #[doc = crate::macros::hal_type_vulkan!("AccelerationStructure")]
    #[doc = crate::macros::hal_type_metal!("AccelerationStructure")]
    #[doc = crate::macros::hal_type_dx12!("AccelerationStructure")]
    #[doc = crate::macros::hal_type_gles!("AccelerationStructure")]
    ///
    /// # Deadlocks
    ///
    /// - The returned guard holds a read-lock on a device-local "destruction"
    ///   lock, which will cause all calls to `destroy` to block until the
    ///   guard is released.
    ///
    /// # Errors
    ///
    /// This method will return None if:
    /// - The acceleration structure is not from the backend specified by `A`.
    /// - The acceleration structure is from the `webgpu` or `custom` backend.
    ///
    /// # Safety
    ///
    /// - The returned resource must not be destroyed unless the guard
    ///   is the last reference to it and it is not in use by the GPU.
    ///   The guard and handle may be dropped at any time however.
    /// - All the safety requirements of wgpu-hal must be upheld.
    ///
    /// [`A::AccelerationStructure`]: hal::Api::AccelerationStructure
    #[cfg(wgpu_core)]
    pub unsafe fn as_hal<A: hal::Api>(
        &mut self,
    ) -> Option<impl Deref<Target = A::AccelerationStructure>> {
        let tlas = self.inner.as_core_opt()?;
        unsafe { tlas.as_hal::<A>() }
    }

    /// Returns custom implementation of Tlas (if custom backend and is internally T)
    #[cfg(custom)]
    pub fn as_custom<T: crate::custom::TlasInterface>(&self) -> Option<&T> {
        self.inner.as_custom()
    }
    /// Returns the index of the first instance that has not been modified since the last build.
    /// Custom backends use this to perform partial TLAS updates.
    #[cfg(custom)]
    pub fn lowest_unmodified(&self) -> u32 {
        self.lowest_unmodified
    }

    /// Build this TLAS from scratch the next time it is built, even where it
    /// would be updated ([`AccelerationStructureUpdateMode::PreferUpdate`]
    /// with [`AccelerationStructureFlags::ALLOW_UPDATE`] and an unchanged
    /// number of instances). Updates keep the structure's shape, so tracing
    /// slows down as instances move away from where they were built.
    ///
    /// [`AccelerationStructureUpdateMode::PreferUpdate`]: wgt::AccelerationStructureUpdateMode::PreferUpdate
    /// [`AccelerationStructureFlags::ALLOW_UPDATE`]: wgt::AccelerationStructureFlags::ALLOW_UPDATE
    pub fn rebuild_next(&mut self) {
        self.changes.state.lock().2 = true;
    }

    /// Get a reference to all instances.
    pub fn get(&self) -> &[Option<TlasInstance>] {
        &self.instances
    }

    /// Get a mutable slice to a range of instances.
    /// Returns None if the range is out of bounds.
    /// All elements from the lowest accessed index up are marked as modified.
    // this recommendation is not useful yet, but is likely to be when ability to update arrives or possible optimisations for building get implemented.
    /// For best performance it is recommended to prefer access to low elements and modify higher elements as little as possible.
    /// This can be done by ordering instances from the most to the least used. It is recommended
    /// to use [`Self::index_mut`] unless the option if out of bounds is required
    pub fn get_mut_slice(&mut self, range: Range<usize>) -> Option<&mut [Option<TlasInstance>]> {
        if range.end > self.instances.len() {
            return None;
        }
        if range.end as u32 > self.lowest_unmodified {
            self.lowest_unmodified = range.end as u32;
        }
        self.changes.mark(range.clone());
        Some(&mut self.instances[range])
    }

    /// Get a single mutable reference to an instance.
    /// Returns None if the range is out of bounds.
    /// All elements from the lowest accessed index up are marked as modified.
    // this recommendation is not useful yet, but is likely to be when ability to update arrives or possible optimisations for building get implemented.
    /// For best performance it is recommended to prefer access to low elements and modify higher elements as little as possible.
    /// This can be done by ordering instances from the most to the least used. It is recommended
    /// to use [`Self::index_mut`] unless the option if out of bounds is required
    pub fn get_mut_single(&mut self, index: usize) -> Option<&mut Option<TlasInstance>> {
        if index >= self.instances.len() {
            return None;
        }
        if index as u32 + 1 > self.lowest_unmodified {
            self.lowest_unmodified = index as u32 + 1;
        }
        self.changes.mark(index..index + 1);
        Some(&mut self.instances[index])
    }

    /// Get the binding resource for the underling acceleration structure, to be used when creating a [`BindGroup`]
    ///
    /// [`BindGroup`]: super::BindGroup
    pub fn as_binding(&self) -> BindingResource<'_> {
        BindingResource::AccelerationStructure(self)
    }
}

impl Index<usize> for Tlas {
    type Output = Option<TlasInstance>;

    fn index(&self, index: usize) -> &Self::Output {
        self.instances.index(index)
    }
}

impl Index<Range<usize>> for Tlas {
    type Output = [Option<TlasInstance>];

    fn index(&self, index: Range<usize>) -> &Self::Output {
        self.instances.index(index)
    }
}

impl IndexMut<usize> for Tlas {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        let idx = self.instances.index_mut(index);
        if index as u32 + 1 > self.lowest_unmodified {
            self.lowest_unmodified = index as u32 + 1;
        }
        self.changes.mark(index..index + 1);
        idx
    }
}

impl IndexMut<Range<usize>> for Tlas {
    fn index_mut(&mut self, index: Range<usize>) -> &mut Self::Output {
        let idx = self.instances.index_mut(index.clone());
        if index.end > self.lowest_unmodified as usize {
            self.lowest_unmodified = index.end as u32;
        }
        self.changes.mark(index);
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::{Changes, MAX_CHANGES};
    use alloc::vec;

    #[test]
    fn changes_cover_the_marked_instances_until_taken() {
        let changes = Changes::new();
        // Nothing marked: an empty range, and the builds count up.
        assert_eq!(changes.take(), (0, vec![], false));
        // Apart, twice the same, touching and overlapping ranges.
        changes.mark(7..8);
        changes.mark(7..8);
        changes.mark(3..5);
        changes.mark(5..6);
        changes.mark(20..30);
        changes.mark(25..40);
        changes.state.lock().2 = true;
        assert_eq!(changes.take(), (1, vec![3..6, 7..8, 20..40], true));
        assert_eq!(changes.take(), (2, vec![], false));
        // Too many to keep apart: one range over them all.
        for slot in 0..2 * MAX_CHANGES {
            changes.mark(2 * slot..2 * slot + 1);
        }
        let (_, ranges, _) = changes.take();
        assert!(ranges.len() <= MAX_CHANGES);
        assert_eq!(ranges[0].start, 0);
        assert_eq!(ranges.last().unwrap().end, 4 * MAX_CHANGES as u32 - 1);
        // A clone tracks instances of its own.
        assert_ne!(changes.clone().id, changes.id);
        assert_eq!(changes.clone().take().0, 0);
    }
}
