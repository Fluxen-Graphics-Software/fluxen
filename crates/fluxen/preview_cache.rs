use std::collections::VecDeque;

/// Owns completed preview results under exact host-supplied dependency keys.
///
/// Include the selected graph dependencies, input identities, frame time and preview geometry
/// in each key. Insert only successful readbacks. Byte charges cover the logical payloads
/// reported by the host, without allocator overhead or GPU memory accounting.
#[derive(Debug)]
pub struct GraphPreviewCache<K, V> {
    entries: VecDeque<(K, V, usize)>,
    byte_limit: usize,
    entry_limit: usize,
    retained_bytes: usize,
}

impl<K: Eq, V> GraphPreviewCache<K, V> {
    /// Creates an empty cache with the given maximum charged bytes and entries.
    pub fn new(byte_limit: usize, entry_limit: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            byte_limit,
            entry_limit,
            retained_bytes: 0,
        }
    }

    /// Retrieves a completed result and its byte charge, refreshing its recency.
    pub fn get(&mut self, key: &K) -> Option<(&V, usize)> {
        let index = self
            .entries
            .iter()
            .position(|(stored, _, _)| stored == key)?;
        let entry = self.entries.remove(index)?;
        self.entries.push_back(entry);
        self.entries.back().map(|(_, value, bytes)| (value, *bytes))
    }

    /// Returns whether a payload can fit within the configured limits on its own.
    pub fn can_store(&self, charged_bytes: usize) -> bool {
        self.entry_limit != 0 && charged_bytes <= self.byte_limit
    }

    /// Inserts a completed result and evicts least recent entries as needed.
    /// An entry that exceeds the limits leaves the cache untouched.
    pub fn insert(&mut self, key: K, value: V, charged_bytes: usize) -> bool {
        if !self.can_store(charged_bytes) {
            return false;
        }
        if let Some(index) = self
            .entries
            .iter()
            .position(|(stored, _, _)| *stored == key)
            && let Some((_, _, old_bytes)) = self.entries.remove(index)
        {
            self.retained_bytes -= old_bytes;
        }
        while self.entries.len() >= self.entry_limit
            || self.retained_bytes > self.byte_limit - charged_bytes
        {
            let (_, _, evicted_bytes) = self.entries.pop_front().expect("cache exceeds its budget");
            self.retained_bytes -= evicted_bytes;
        }
        self.retained_bytes += charged_bytes;
        self.entries.push_back((key, value, charged_bytes));
        true
    }

    /// Returns the least recently used key without changing recency.
    pub fn oldest_key(&self) -> Option<&K> {
        self.entries.front().map(|(key, _, _)| key)
    }

    /// Drops the owned entries and resets their charged byte total.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.retained_bytes = 0;
    }

    /// Returns the combined byte charges retained by the cache.
    pub const fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Returns the number of retained results.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the cache has no results.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
