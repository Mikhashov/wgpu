use alloc::{sync::Arc, vec::Vec};

use hashbrown::HashMap;
use parking_lot::Mutex;

const MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_ENTRIES: usize = 4096;
const ENTRY_HEADER: usize = size_of::<[u8; 32]>() + size_of::<u32>();

#[derive(Debug, Default)]
pub struct PipelineCache {
    entries: Mutex<Entries>,
}

impl crate::DynPipelineCache for PipelineCache {}

#[derive(Debug, Default)]
struct Entries {
    shaders: HashMap<[u8; 32], Arc<[u8]>>,
    size: usize,
}

impl PipelineCache {
    pub(super) fn from_data(data: Option<&[u8]>) -> Self {
        Self {
            entries: Mutex::new(data.and_then(Entries::parse).unwrap_or_default()),
        }
    }

    pub(super) fn get(&self, key: &[u8; 32]) -> Option<Arc<[u8]>> {
        self.entries.lock().shaders.get(key).cloned()
    }

    pub(super) fn insert(&self, key: [u8; 32], bytes: &[u8]) {
        let mut entries = self.entries.lock();
        if entries.shaders.len() < MAX_ENTRIES
            && bytes.len() + ENTRY_HEADER <= MAX_BYTES - entries.size
            && !entries.shaders.contains_key(&key)
        {
            entries.shaders.insert(key, bytes.into());
            entries.size += ENTRY_HEADER + bytes.len();
        }
    }

    pub(super) fn data(&self) -> Vec<u8> {
        let entries = self.entries.lock();
        let mut data = Vec::with_capacity(entries.size);
        for (key, bytes) in &entries.shaders {
            data.extend_from_slice(key);
            data.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            data.extend_from_slice(bytes);
        }
        data
    }
}

impl Entries {
    fn parse(mut data: &[u8]) -> Option<Self> {
        if data.len() > MAX_BYTES {
            return None;
        }
        let mut entries = Self {
            size: data.len(),
            ..Default::default()
        };
        while !data.is_empty() {
            let (header, rest) = data.split_at_checked(ENTRY_HEADER)?;
            let (key, len) = header.split_at(32);
            let len = u32::from_le_bytes(len.try_into().ok()?) as usize;
            let (dxil, rest) = rest.split_at_checked(len)?;
            let key = key.try_into().ok()?;
            if entries.shaders.len() == MAX_ENTRIES
                || !dxil.starts_with(b"DXBC")
                || entries.shaders.insert(key, dxil.into()).is_some()
            {
                return None;
            }
            data = rest;
        }
        Some(entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_entire_payload_before_reuse() {
        let cache = PipelineCache::default();
        let key = [1; 32];
        cache.insert(key, b"DXBC shader");
        cache.insert(key, b"DXBC duplicate");
        let data = cache.data();
        assert_eq!(
            &*PipelineCache::from_data(Some(&data)).get(&key).unwrap(),
            b"DXBC shader",
        );
        for truncated in [&data[..1], &data[..ENTRY_HEADER], &data[..data.len() - 1]] {
            assert!(PipelineCache::from_data(Some(truncated))
                .get(&key)
                .is_none());
        }
        let duplicate = [data.as_slice(), data.as_slice()].concat();
        assert!(PipelineCache::from_data(Some(&duplicate))
            .get(&key)
            .is_none());
    }
}
