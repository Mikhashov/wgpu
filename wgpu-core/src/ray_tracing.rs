// Ray tracing
// Major missing optimizations (no api surface changes needed):
// - use custom tracker to track build state
// - no forced rebuilt (build mode deduction)
// - lazy instance buffer allocation
// - maybe share scratch and instance staging buffer allocation
// - partial instance buffer uploads (api surface already designed with this in mind)
// - Batch BLAS read-backs (if it shows up in performance).
// - ([non performance] extract function in build (rust function extraction with guards is a pain))

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::{ops::Range, sync::atomic::Ordering};

#[cfg(feature = "serde")]
use macro_rules_attribute::apply;
use thiserror::Error;
use wgt::{
    error::{ErrorType, WebGpuError},
    AccelerationStructureGeometryFlags, BufferAddress, IndexFormat, VertexFormat,
};

#[cfg(feature = "serde")]
use crate::command::serde_object_reference_struct;
use crate::{
    command::{ArcReferences, EncoderStateError, ReferenceType},
    device::{DeviceError, MissingFeatures},
    resource::{
        self, Blas, BlasCompactCallback, BlasPrepareCompactResult, DestroyedResourceError,
        InvalidResourceError, Labeled, MissingBufferUsageError, ParentDevice, ResourceErrorIdent,
        Tlas, TlasIntersectionType,
    },
};

#[derive(Clone, Debug, Error)]
pub enum CreateBlasError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),
    #[error(
        "Only one of 'index_count' and 'index_format' was provided (either provide both or none)"
    )]
    MissingIndexData,
    #[error("Provided format was not within allowed formats. Provided format: {0:?}. Allowed formats: {1:?}")]
    InvalidVertexFormat(VertexFormat, Vec<VertexFormat>),
    #[error("Limit `max_blas_geometry_count` is {0}, but the BLAS had {1} geometries")]
    TooManyGeometries(u32, u32),
    #[error(
        "Limit `max_blas_primitive_count` is {0}, but the BLAS had a maximum of {1} primitives"
    )]
    TooManyPrimitives(u32, u32),
}

impl WebGpuError for CreateBlasError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Device(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::MissingIndexData
            | Self::InvalidVertexFormat(..)
            | Self::TooManyGeometries(..)
            | Self::TooManyPrimitives(..) => ErrorType::Validation,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum CreateTlasError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),
    #[error("Flag {0:?} is not allowed on a TLAS")]
    DisallowedFlag(wgt::AccelerationStructureFlags),
    #[error("Limit `max_tlas_instance_count` is {0}, but the TLAS had a maximum of {1} instances")]
    TooManyInstances(u32, u32),
}

impl WebGpuError for CreateTlasError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Device(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::DisallowedFlag(..) | Self::TooManyInstances(..) => ErrorType::Validation,
        }
    }
}

/// Error encountered while attempting to do a copy on a command encoder.
#[derive(Clone, Debug, Error)]
pub enum BuildAccelerationStructureError {
    #[error(transparent)]
    EncoderState(#[from] EncoderStateError),

    #[error(transparent)]
    Device(#[from] DeviceError),

    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),

    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),

    #[error(transparent)]
    MissingBufferUsage(#[from] MissingBufferUsageError),

    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),

    #[error(
        "Data range of {region_size} B starting at offset {offset} would overrun the size {buffer_size} of buffer {buffer_ident:?}"
    )]
    InsufficientBufferSize {
        buffer_ident: ResourceErrorIdent,
        offset: BufferAddress,
        region_size: BufferAddress,
        buffer_size: BufferAddress,
    },

    #[error(
        "Offset {offset}, computed as {count} times {stride} B, exceeds the maximum addressable offset 2^32 - 1 within buffer {buffer_ident:?}"
    )]
    OffsetLimitedTo4GB {
        buffer_ident: ResourceErrorIdent,
        offset: BufferAddress,
        count: BufferAddress,
        stride: BufferAddress,
    },

    #[error("Buffer {0:?} associated offset doesn't align with the index type")]
    UnalignedIndexBufferOffset(ResourceErrorIdent),

    #[error("Buffer {0:?} associated offset is unaligned")]
    UnalignedTransformBufferOffset(ResourceErrorIdent),

    #[error("Buffer {0:?} associated index count not divisible by 3 (count: {1}")]
    InvalidIndexCount(ResourceErrorIdent, u32),

    #[error("Buffer {0:?} associated data contains None")]
    MissingAssociatedData(ResourceErrorIdent),

    #[error(
        "Blas {0:?} build sizes to may be greater than the descriptor at build time specified"
    )]
    IncompatibleBlasBuildSizes(ResourceErrorIdent),

    #[error("Blas {0:?} flags are different, creation flags: {1:?}, provided: {2:?}")]
    IncompatibleBlasFlags(
        ResourceErrorIdent,
        AccelerationStructureGeometryFlags,
        AccelerationStructureGeometryFlags,
    ),

    #[error("Blas {0:?} build vertex count is greater than creation count (needs to be less than or equal to), creation: {1:?}, build: {2:?}")]
    IncompatibleBlasVertexCount(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} vertex formats are different, creation format: {1:?}, provided: {2:?}")]
    DifferentBlasVertexFormats(ResourceErrorIdent, VertexFormat, VertexFormat),

    #[error("Blas {0:?} stride was required to be at least {1} but stride given was {2}")]
    VertexStrideTooSmall(ResourceErrorIdent, u64, u64),

    #[error("Blas {0:?} stride was required to be a multiple of {1} but stride given was {2}")]
    VertexStrideUnaligned(ResourceErrorIdent, u64, u64),

    #[error("Blas {0:?} index count was provided at creation or building, but not the other")]
    BlasIndexCountProvidedMismatch(ResourceErrorIdent),

    #[error("Blas {0:?} build index count is greater than creation count (needs to be less than or equal to), creation: {1:?}, build: {2:?}")]
    IncompatibleBlasIndexCount(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} index formats are different, creation format: {1:?}, provided: {2:?}")]
    DifferentBlasIndexFormats(ResourceErrorIdent, Option<IndexFormat>, Option<IndexFormat>),

    #[error("Blas {0:?} is compacted and so cannot be built")]
    CompactedBlas(ResourceErrorIdent),

    #[error("Blas {0:?} build sizes require index buffer but none was provided")]
    MissingIndexBuffer(ResourceErrorIdent),

    #[error("Tlas {0:?} instance {1} contains an invalid custom data (more than 24bits)")]
    TlasInvalidCustomData(ResourceErrorIdent, usize),

    #[error("Tlas {0:?} must have one instance per changed slot")]
    TlasInvalidChangeRanges(ResourceErrorIdent),

    #[error(
        "Tlas {0:?} has {1} active instances but only {2} are allowed as specified by the descriptor at creation"
    )]
    TlasInstanceCountExceeded(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} has flag USE_TRANSFORM but the transform buffer is missing")]
    TransformMissing(ResourceErrorIdent),

    #[error("Blas {0:?} is missing the flag USE_TRANSFORM but the transform buffer is set")]
    UseTransformMissing(ResourceErrorIdent),
    #[error(
        "Tlas {0:?} dependent {1:?} is missing AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN"
    )]
    TlasDependentMissingVertexReturn(ResourceErrorIdent, ResourceErrorIdent),

    #[error("Blas {0:?} geometry kind at creation does not match build (triangles vs AABBs)")]
    BlasGeometryKindMismatch(ResourceErrorIdent),

    #[error(
        "Blas {0:?} build AABB primitive count is greater than creation count (creation: {1}, build: {2})"
    )]
    IncompatibleBlasAabbPrimitiveCount(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} AABB primitive offset must be a multiple of 8")]
    UnalignedAabbPrimitiveOffset(ResourceErrorIdent),

    #[error("Blas {0:?} AABB stride is invalid (must be >= {1} and a multiple of 8)")]
    InvalidAabbStride(ResourceErrorIdent, BufferAddress),
    #[error(
        "Tlas {0:?} instance {1} contains an intersection index {2} which is greater than 2^24 - 1"
    )]
    TlasInvalidIntersectionIndex(ResourceErrorIdent, usize, u32),

    #[error("Tlas instance has invalid flags {0:?}")]
    TlasInstanceFlagsInvalid(wgt::AccelerationStructureInstanceFlags),
}

impl WebGpuError for BuildAccelerationStructureError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::EncoderState(e) => e.webgpu_error_type(),
            Self::Device(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::DestroyedResource(e) => e.webgpu_error_type(),
            Self::MissingBufferUsage(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::InsufficientBufferSize { .. }
            | Self::OffsetLimitedTo4GB { .. }
            | Self::UnalignedIndexBufferOffset(..)
            | Self::UnalignedTransformBufferOffset(..)
            | Self::InvalidIndexCount(..)
            | Self::MissingAssociatedData(..)
            | Self::IncompatibleBlasBuildSizes(..)
            | Self::IncompatibleBlasFlags(..)
            | Self::IncompatibleBlasVertexCount(..)
            | Self::DifferentBlasVertexFormats(..)
            | Self::VertexStrideTooSmall(..)
            | Self::VertexStrideUnaligned(..)
            | Self::BlasIndexCountProvidedMismatch(..)
            | Self::IncompatibleBlasIndexCount(..)
            | Self::DifferentBlasIndexFormats(..)
            | Self::CompactedBlas(..)
            | Self::MissingIndexBuffer(..)
            | Self::TlasInvalidCustomData(..)
            | Self::TlasInvalidChangeRanges(..)
            | Self::TlasInstanceCountExceeded(..)
            | Self::TransformMissing(..)
            | Self::UseTransformMissing(..)
            | Self::TlasDependentMissingVertexReturn(..)
            | Self::TlasInvalidIntersectionIndex(..)
            | Self::BlasGeometryKindMismatch(..)
            | Self::IncompatibleBlasAabbPrimitiveCount(..)
            | Self::UnalignedAabbPrimitiveOffset(..)
            | Self::InvalidAabbStride(..)
            | Self::TlasInstanceFlagsInvalid(..) => ErrorType::Validation,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum ValidateAsActionsError {
    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),

    #[error("Tlas {0:?} is used before it is built")]
    UsedUnbuiltTlas(ResourceErrorIdent),

    #[error("Blas {0:?} is used before it is built (in Tlas {1:?})")]
    UsedUnbuiltBlas(ResourceErrorIdent, ResourceErrorIdent),

    #[error("Blas {0:?} is newer than the containing Tlas {1:?}")]
    BlasNewerThenTlas(ResourceErrorIdent, ResourceErrorIdent),

    #[error("Tlas {0:?} has an intersection index {1:?} out of bounds of the length of the intersection array {2:?}")]
    TlasIntersectionInvalid(ResourceErrorIdent, u32, u32),

    #[error("An instance of Tlas {0:?} requires an intersection type of {1:?} for index {2}, but got {3:?}")]
    TlasInstancesIntersectionIndicesDiffer(
        ResourceErrorIdent,
        crate::ray_tracing_pipeline::RayTracingIntersectionType,
        u32,
        Option<crate::ray_tracing_pipeline::RayTracingIntersectionType>,
    ),
    #[error("Tlas {0:?} was updated or built with only its changed instances, and another build of it was submitted since that was recorded")]
    TlasBuiltOutOfOrder(ResourceErrorIdent),
}

impl WebGpuError for ValidateAsActionsError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::DestroyedResource(e) => e.webgpu_error_type(),
            Self::UsedUnbuiltTlas(..)
            | Self::UsedUnbuiltBlas(..)
            | Self::BlasNewerThenTlas(..)
            | Self::TlasIntersectionInvalid(..)
            | Self::TlasInstancesIntersectionIndicesDiffer(..)
            | Self::TlasBuiltOutOfOrder(..) => ErrorType::Validation,
        }
    }
}

#[derive(Debug)]
pub struct BlasTriangleGeometry<'a, Buffer = Arc<resource::Buffer>> {
    pub size: &'a wgt::BlasTriangleGeometrySizeDescriptor,
    pub vertex_buffer: Buffer,
    pub index_buffer: Option<Buffer>,
    pub transform_buffer: Option<Buffer>,
    pub first_vertex: u32,
    pub vertex_stride: BufferAddress,
    pub first_index: Option<u32>,
    pub transform_buffer_offset: Option<BufferAddress>,
}

#[derive(Debug)]
pub struct BlasAabbGeometry<'a, Buffer = Arc<resource::Buffer>> {
    pub size: &'a wgt::BlasAABBGeometrySizeDescriptor,
    pub stride: BufferAddress,
    pub aabb_buffer: Buffer,
    pub primitive_offset: u32,
}

pub enum BlasGeometries<'a, Buffer = Arc<resource::Buffer>> {
    TriangleGeometries(Box<dyn Iterator<Item = BlasTriangleGeometry<'a, Buffer>> + 'a>),
    AabbGeometries(Box<dyn Iterator<Item = BlasAabbGeometry<'a, Buffer>> + 'a>),
}

pub struct BlasBuildEntry<'a, Blas = Arc<resource::Blas>, Buffer = Arc<resource::Buffer>> {
    pub blas: Blas,
    pub geometries: BlasGeometries<'a, Buffer>,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TlasBuildEntry<Tlas = Arc<resource::Tlas>, Buffer = Arc<resource::Buffer>> {
    pub tlas: Tlas,
    pub instance_buffer: Buffer,
    pub instance_count: u32,
}

#[derive(Debug)]
pub struct TlasInstance<'a, Blas = Arc<resource::Blas>> {
    pub blas: Blas,
    pub transform: &'a [f32; 12],
    pub custom_data: u32,
    pub mask: u8,
    pub intersection_index: u32,
    pub flags: wgt::AccelerationStructureInstanceFlags,
}

pub struct TlasPackage<'a, Tlas = Arc<resource::Tlas>, Blas = Arc<resource::Blas>> {
    pub tlas: Tlas,
    pub instances: Box<dyn Iterator<Item = Option<TlasInstance<'a, Blas>>> + 'a>,
    pub lowest_unmodified: u32,
    /// What changed since the caller's previous build of these instances, to
    /// convert and upload only that. `None` uploads every instance.
    pub changes: Option<TlasChanges<'a>>,
    /// Build from scratch even where the top level could be updated
    /// ([`wgt::AccelerationStructureUpdateMode::PreferUpdate`]).
    pub rebuild: bool,
}

/// Which instances of a [`TlasPackage`] changed since the previous build
/// call made with the same `source`.
pub struct TlasChanges<'a> {
    /// The caller's object that tracks the changes of one list of instances
    /// (never 0, unique among them).
    pub source: u64,
    /// Build calls made with `source` before this one.
    pub seq: u32,
    /// The slots of [`TlasPackage::instances`] that may differ from the ones
    /// `source` passed in its previous call, as ranges in ascending order
    /// that do not overlap; the number of slots never changes.
    pub dirty: Vec<Range<u32>>,
    /// The instances of the `dirty` slots, in that order.
    pub instances: Box<dyn Iterator<Item = Option<TlasInstance<'a>>> + 'a>,
}

/// What one recorded build of a top level uploads and refers to.
#[derive(Debug)]
pub struct TlasBuildData {
    /// Hal instances to upload: where in the instance buffer each part of
    /// `bytes` goes.
    pub(crate) bytes: Vec<u8>,
    pub(crate) uploads: Vec<(u64, Range<usize>)>,
    /// Instances in the whole top level.
    pub(crate) instance_count: u32,
    pub(crate) dependencies: Arc<Vec<Arc<Blas>>>,
    pub(crate) max_intersection_idx: Option<u32>,
    pub(crate) required_intersection_types: Arc<[TlasIntersectionType]>,
    /// Number of this build among the top level's recorded ones (from 1).
    pub(crate) serial: u64,
    /// A build that uploads a part of the instances or updates the
    /// structure: the serial of the build whose instances the buffer and
    /// the structure must hold when this one runs.
    pub(crate) base: Option<u64>,
    /// Update the structure in place instead of building it.
    pub(crate) update: bool,
}

/// The instances of a top level as of its last recorded build.
#[derive(Debug, Default)]
pub(crate) struct TlasRetained {
    /// [`TlasChanges::source`] and [`TlasChanges::seq`] of that build (0: none tracks them).
    pub(crate) source: u64,
    pub(crate) seq: u32,
    /// [`TlasBuildData::serial`] of that build.
    pub(crate) serial: u64,
    /// Each slot's bottom level and hal instance bytes.
    slots: Vec<Option<(Arc<Blas>, u32)>>,
    bytes: Vec<u8>,
    /// Slots holding an instance.
    count: u32,
    /// The bottom levels in use, each once: with the number of slots using
    /// them by address, and as the list builds refer to.
    uses: crate::FastHashMap<(usize, u32), (Arc<Blas>, u32)>,
    dependencies: Arc<Vec<Arc<Blas>>>,
    max_intersection_idx: Option<u32>,
    required_intersection_types: Arc<[TlasIntersectionType]>,
}

impl TlasRetained {
    pub(crate) fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Takes `instances` as the slots of the `dirty` ranges in order, or as
    /// every slot, and returns the build that brings the instance buffer of
    /// `tlas` from the last recorded build's contents to these: an update of
    /// the structure that build left where `update` allows one and the
    /// number of instances stays.
    pub(crate) fn apply(
        &mut self,
        tlas: &Tlas,
        dirty: Option<&[Range<u32>]>,
        instances: &[Option<ArcTlasInstance>],
        update: bool,
    ) -> Result<TlasBuildData, BuildAccelerationStructureError> {
        let count_before = self.count;
        let stride = tlas.device.alignments.raw_tlas_instance_size as usize;
        let partial = dirty.is_some();
        if !partial {
            self.slots.clear();
            self.slots.resize(instances.len(), None);
            self.bytes.clear();
            self.bytes.resize(instances.len() * stride, 0);
            self.count = 0;
            self.uses.clear();
        }
        let every = 0..instances.len() as u32;
        let ranges = dirty.unwrap_or(core::slice::from_ref(&every));

        // Whether the instances after these move in the buffer (it holds no
        // empty slots), and whether the set of bottom levels changes.
        let mut moved = !partial;
        let mut relinked = !partial;
        // An instance without a bottom level's address is inactive, and
        // becoming active or inactive takes a build.
        let mut inactive = false;
        let mut rest = instances;
        let mut encoded = Vec::with_capacity(stride);
        for range in ranges {
            let (changed, after) = rest.split_at(range.len());
            rest = after;
            for (slot, instance) in (range.start as usize..).zip(changed) {
                let binding = instance
                    .as_ref()
                    .map(|instance| (&instance.blas, instance.intersection_index));
                let was = &mut self.slots[slot];
                if let Some(instance) = instance {
                    let blas = &instance.blas;
                    blas.check_is_valid()?;
                    blas.same_device(&tlas.device)?;
                    if instance.custom_data >= 1 << 24 {
                        return Err(BuildAccelerationStructureError::TlasInvalidCustomData(
                            tlas.error_ident(),
                            slot,
                        ));
                    }
                    if instance.flags.contains(
                        wgt::AccelerationStructureInstanceFlags::FORCE_NO_OPAQUE
                            | wgt::AccelerationStructureInstanceFlags::FORCE_OPAQUE,
                    ) {
                        return Err(BuildAccelerationStructureError::TlasInstanceFlagsInvalid(
                            instance.flags,
                        ));
                    }
                    if instance.intersection_index >= 1 << 24 {
                        return Err(
                            BuildAccelerationStructureError::TlasInvalidIntersectionIndex(
                                tlas.error_ident(),
                                slot,
                                instance.intersection_index,
                            ),
                        );
                    }
                    if instance.intersection_index != 0 {
                        tlas.device
                            .require_features(wgt::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES)?;
                    }
                    if tlas
                        .flags
                        .contains(wgt::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN)
                        && !blas
                            .flags
                            .contains(wgt::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN)
                    {
                        return Err(
                            BuildAccelerationStructureError::TlasDependentMissingVertexReturn(
                                tlas.error_ident(),
                                blas.error_ident(),
                            ),
                        );
                    }

                    encoded.clear();
                    tlas.device.raw().tlas_instance_to_bytes(
                        hal::TlasInstance {
                            transform: instance.transform,
                            custom_data: instance.custom_data,
                            mask: instance.mask,
                            blas_address: blas.handle,
                            pipeline_intersection_data_offset: instance.intersection_index,
                            flags: instance.flags,
                        },
                        &mut encoded,
                    );
                    self.bytes[slot * stride..][..stride].copy_from_slice(&encoded);
                    inactive |= blas.handle == 0
                        || was
                            .as_ref()
                            .is_some_and(|(previous, _)| previous.handle == 0);
                }
                match (was.as_ref(), binding) {
                    (Some((previous, previous_index)), Some((blas, index)))
                        if Arc::ptr_eq(previous, blas) && *previous_index == index =>
                    {
                        continue
                    }
                    (Some(_), None) => {
                        moved = true;
                        self.count -= 1;
                    }
                    (None, Some(_)) => {
                        moved = true;
                        self.count += 1;
                    }
                    _ => {}
                }
                if let Some((blas, index)) = was.take() {
                    let key = (Arc::as_ptr(&blas) as usize, index);
                    let uses = self
                        .uses
                        .get_mut(&key)
                        .expect("a slot's bottom level is counted");
                    uses.1 -= 1;
                    if uses.1 == 0 {
                        self.uses.remove(&key);
                        relinked = true;
                    }
                }
                if let Some((blas, index)) = binding {
                    let uses = self
                        .uses
                        .entry((Arc::as_ptr(blas) as usize, index))
                        .or_insert_with(|| {
                            relinked = true;
                            (blas.clone(), 0)
                        });
                    uses.1 += 1;
                    *was = Some((blas.clone(), index));
                }
            }
        }
        if self.count > tlas.max_instance_count {
            return Err(BuildAccelerationStructureError::TlasInstanceCountExceeded(
                tlas.error_ident(),
                self.count,
                tlas.max_instance_count,
            ));
        }
        if relinked {
            let mut seen_blases = crate::FastHashSet::default();
            let mut intersection_types = crate::FastHashSet::default();
            let mut dependencies = Vec::new();
            for (&(ptr, index), (blas, _)) in &self.uses {
                if seen_blases.insert(ptr) {
                    dependencies.push(blas.clone());
                }
                intersection_types.insert(TlasIntersectionType {
                    index,
                    required_intersection_ty: match blas.sizes {
                        wgt::BlasGeometrySizeDescriptors::Triangles { .. } => {
                            crate::ray_tracing_pipeline::RayTracingIntersectionType::Triangle
                        }
                        wgt::BlasGeometrySizeDescriptors::AABBs { .. } => {
                            crate::ray_tracing_pipeline::RayTracingIntersectionType::AABB
                        }
                    },
                });
            }
            self.dependencies = Arc::new(dependencies);
            self.max_intersection_idx = intersection_types.iter().map(|ty| ty.index).max();
            self.required_intersection_types = intersection_types.into_iter().collect();
        }

        // The changed slots' instances, or everything from the first of them
        // on where instances moved, as they lie in the instance buffer.
        let rest_of_buffer = ranges.first().map_or(0, |range| range.start)..self.slots.len() as u32;
        let spans = if moved {
            core::slice::from_ref(&rest_of_buffer)
        } else {
            ranges
        };
        let full = self.count as usize == self.slots.len();
        let mut bytes = Vec::new();
        let mut uploads = Vec::new();
        let (mut at, mut before) = (0, 0);
        for span in spans {
            let (start, end) = (span.start as usize, span.end as usize);
            before += if full {
                start - at
            } else {
                self.slots[at..start].iter().flatten().count()
            };
            let from = bytes.len();
            for slot in start..end {
                if self.slots[slot].is_some() {
                    bytes.extend_from_slice(&self.bytes[slot * stride..][..stride]);
                }
            }
            if bytes.len() > from {
                uploads.push(((before * stride) as u64, from..bytes.len()));
            }
            before += (bytes.len() - from) / stride;
            at = end;
        }

        // An update keeps the number of instances (Vulkan: `primitiveCount`
        // as in the last build) and which of them are active; their
        // transforms, masks, custom data and bottom levels may change. Empty
        // slots are not written to the instance buffer at all.
        let update = update && !inactive && self.count == count_before && self.count != 0;
        let base = (partial || update).then_some(self.serial);
        self.serial = tlas.build_serial.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(TlasBuildData {
            bytes,
            uploads,
            instance_count: self.count,
            dependencies: self.dependencies.clone(),
            max_intersection_idx: self.max_intersection_idx,
            required_intersection_types: self.required_intersection_types.clone(),
            serial: self.serial,
            base,
            update,
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TlasBuild {
    pub tlas: Arc<Tlas>,
    pub dependencies: Arc<Vec<Arc<Blas>>>,
    pub max_intersection_idx: Option<u32>,
    pub required_intersection_types: Arc<[TlasIntersectionType]>,
    pub serial: u64,
    pub base: Option<u64>,
}

pub(crate) type TlasBuildSerials = crate::FastHashMap<crate::track::TrackerIndex, (Arc<Tlas>, u64)>;

#[derive(Debug, Clone, Default)]
pub(crate) struct AsBuild {
    pub blas_s_built: Vec<Arc<Blas>>,
    pub tlas_s_built: Vec<TlasBuild>,
}

impl AsBuild {
    pub(crate) fn with_capacity(blas: usize, tlas: usize) -> Self {
        Self {
            blas_s_built: Vec::with_capacity(blas),
            tlas_s_built: Vec::with_capacity(tlas),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AsAction {
    Build(AsBuild),
    /// A [`Tlas`] has been bound and used by any pass. The [`Blas`]es it
    /// was built with must be validated to have not been built after the
    /// [`Tlas`] as backends have undefined behaviour on this (it would
    /// cause AABBs to be incorrect, etc.)
    BindTlas(Arc<Tlas>),
    /// A [`RayTracingPipeline`] has had a `trace_rays` call on it.
    /// This [`Tlas`] has been put in a bindgroup, and so the validation
    /// must ensure that the maximum intersection index in the [`Tlas`] is
    /// less than the length of the intersection group array and that the
    /// types of the [`Blas`]es are the same as those of the
    /// [`RayTracingPipeline`].
    ///
    /// [`RayTracingPipeline`]: crate::ray_tracing_pipeline::RayTracingPipeline
    TraceTlas(
        Arc<Tlas>,
        Arc<[crate::ray_tracing_pipeline::RayTracingIntersectionType]>,
    ),
}

/// Like [`BlasTriangleGeometry`], but with owned data.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedBlasTriangleGeometry<R: ReferenceType> {
    pub size: wgt::BlasTriangleGeometrySizeDescriptor,
    pub vertex_buffer: R::Buffer,
    pub index_buffer: Option<R::Buffer>,
    pub transform_buffer: Option<R::Buffer>,
    pub first_vertex: u32,
    pub vertex_stride: BufferAddress,
    pub first_index: Option<u32>,
    pub transform_buffer_offset: Option<BufferAddress>,
}

pub type ArcBlasTriangleGeometry = OwnedBlasTriangleGeometry<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedBlasAabbGeometry<R: ReferenceType> {
    pub size: wgt::BlasAABBGeometrySizeDescriptor,
    pub stride: BufferAddress,
    pub aabb_buffer: R::Buffer,
    pub primitive_offset: u32,
}

pub type ArcBlasAabbGeometry = OwnedBlasAabbGeometry<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub enum OwnedBlasGeometries<R: ReferenceType> {
    TriangleGeometries(Vec<OwnedBlasTriangleGeometry<R>>),
    AabbGeometries(Vec<OwnedBlasAabbGeometry<R>>),
}

pub type ArcBlasGeometries = OwnedBlasGeometries<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedBlasBuildEntry<R: ReferenceType> {
    pub blas: R::Blas,
    pub geometries: OwnedBlasGeometries<R>,
}

pub type ArcBlasBuildEntry = OwnedBlasBuildEntry<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedTlasInstance<R: ReferenceType> {
    pub blas: R::Blas,
    pub transform: [f32; 12],
    pub custom_data: u32,
    pub mask: u8,
    pub intersection_index: u32,
    pub flags: wgt::AccelerationStructureInstanceFlags,
}

pub type ArcTlasInstance = OwnedTlasInstance<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedTlasPackage<R: ReferenceType> {
    pub tlas: R::Tlas,
    /// The instances: every slot, or with `build` the ones it uploads.
    pub instances: Vec<Option<OwnedTlasInstance<R>>>,
    pub lowest_unmodified: u32,
    /// The build as recorded, `None` to upload `instances` as every slot.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub build: Option<Arc<TlasBuildData>>,
}

pub type ArcTlasPackage = OwnedTlasPackage<ArcReferences>;

/// [`BlasTriangleGeometry`], without the resources.
#[derive(Debug, Clone)]
pub struct BlasTriangleGeometryInfo {
    pub size: wgt::BlasTriangleGeometrySizeDescriptor,
    pub first_vertex: u32,
    pub vertex_stride: BufferAddress,
    pub first_index: Option<u32>,
    pub transform_buffer_offset: Option<BufferAddress>,
}

#[derive(Clone, Debug, Error)]
pub enum BlasPrepareCompactError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),
    #[error("Compaction is already being prepared")]
    CompactionPreparingAlready,
    #[error("Cannot compact an already compacted BLAS")]
    DoubleCompaction,
    #[error("BLAS is not yet built")]
    NotBuilt,
    #[error("BLAS does not support compaction (is AccelerationStructureFlags::ALLOW_COMPACTION missing?)")]
    CompactionUnsupported,
}

impl WebGpuError for BlasPrepareCompactError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Device(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::CompactionPreparingAlready
            | Self::DoubleCompaction
            | Self::NotBuilt
            | Self::CompactionUnsupported => ErrorType::Validation,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum CompactBlasError {
    #[error(transparent)]
    Encoder(#[from] EncoderStateError),

    #[error(transparent)]
    Device(#[from] DeviceError),

    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),

    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),

    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),

    #[error("BLAS was not prepared for compaction")]
    BlasNotReady,
}

impl WebGpuError for CompactBlasError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Encoder(e) => e.webgpu_error_type(),
            Self::Device(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::DestroyedResource(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::BlasNotReady => ErrorType::Validation,
        }
    }
}

pub type BlasCompactReadyPendingClosure = (Option<BlasCompactCallback>, BlasPrepareCompactResult);
