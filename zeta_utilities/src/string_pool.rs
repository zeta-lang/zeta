use crate::arena::GrowableAtomicBump;
use dashmap::DashMap;
use dashmap::mapref::entry::Entry as DashEntry;
use rkyv::rancor::{Fallible, Source};
use rkyv::string::{ArchivedString, StringResolver};
use rkyv::{Archive, Deserialize, Place, Serialize, SerializeUnsized};
use smallvec::SmallVec;

use std::alloc::AllocError;
use std::collections::HashMap;
use std::fmt::{self, Formatter, Write};
use std::hash::{BuildHasher, Hash, Hasher};
use std::ptr;
use std::str::from_utf8_unchecked;

const FX_INIT: u64 = 0xcbf29ce484222325;
const FX_PRIME: u64 = 0x100000001b3;
const MEGABYTE: usize = 1024 * 1024;

struct SmallVecWriter<const N: usize> {
    buf: SmallVec<u8, N>,
}

impl<const N: usize> SmallVecWriter<N> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            buf: SmallVec::new(),
        }
    }
}

impl<const N: usize> Write for SmallVecWriter<N> {
    #[inline(always)]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }

    #[inline(always)]
    fn write_char(&mut self, c: char) -> fmt::Result {
        self.buf.push(c as u8);
        Ok(())
    }
}

#[derive(Default, Clone, Copy)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = 0u64;

        for &b in bytes {
            acc = acc.wrapping_mul(0x100).wrapping_add(b as u64);
        }

        self.0 = acc;
    }
}

#[derive(Default, Clone, Copy)]
struct IdentityBuild;

impl BuildHasher for IdentityBuild {
    type Hasher = IdentityHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        IdentityHasher::default()
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct VmString {
    offset: *const u8,
    pub length: usize,
}

// The archived representation is an rkyv string.
impl Archive for VmString {
    type Archived = ArchivedString;
    type Resolver = StringResolver;

    fn resolve(&self, resolver: Self::Resolver, out: Place<Self::Archived>) {
        let value = self.as_str();

        ArchivedString::resolve_from_str(value, resolver, out);
    }
}

// Serialize the pointed-to string contents.
impl<S> Serialize<S> for VmString
where
    S: Fallible + ?Sized,
    S::Error: Source,
    str: SerializeUnsized<S>,
{
    fn serialize(&self, serializer: &mut S) -> Result<Self::Resolver, S::Error> {
        let value = self.as_str();

        ArchivedString::serialize_from_str(value, serializer)
    }
}

// Deserialize into a VmString with genuinely static storage.
impl<D> Deserialize<VmString, D> for ArchivedString
where
    D: Fallible + ?Sized,
{
    fn deserialize(&self, _: &mut D) -> Result<VmString, D::Error> {
        let value: &'static str = Box::leak(self.as_str().to_owned().into_boxed_str());

        Ok(VmString {
            offset: value.as_ptr(),
            length: value.len(),
        })
    }
}

impl VmString {
    pub const fn from_static(s: &'static str) -> Self {
        Self {
            offset: s.as_ptr(),
            length: s.len(),
        }
    }
}

impl fmt::Debug for VmString {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for VmString {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl VmString {
    #[inline(always)]
    pub fn as_str(&self) -> &'static str {
        unsafe { from_utf8_unchecked(std::slice::from_raw_parts(self.offset, self.length)) }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &'static [u8] {
        unsafe { std::slice::from_raw_parts(self.offset, self.length) }
    }
}

impl PartialEq for VmString {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        if self.length != other.length {
            return false;
        }

        if self.offset.is_null() || other.offset.is_null() {
            return self.offset == other.offset;
        }

        let (a, b): (&[u8], &[u8]) = unsafe {
            (
                std::slice::from_raw_parts(self.offset, self.length),
                std::slice::from_raw_parts(other.offset, other.length),
            )
        };

        a == b
    }
}

impl Eq for VmString {}

impl Default for VmString {
    #[inline]
    fn default() -> Self {
        Self {
            offset: ptr::null(),
            length: 0,
        }
    }
}

impl Hash for VmString {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        unsafe {
            std::slice::from_raw_parts(self.offset, self.length).hash(state);
        }
    }
}

unsafe impl Send for VmString {}
unsafe impl Sync for VmString {}

type StringBucket = SmallVec<VmString, 2>;

#[derive(Debug, Default)]
pub struct StringPool {
    data_buffer: GrowableAtomicBump<'static>,

    interned_strings: DashMap<u64, StringBucket, IdentityBuild>,
}

#[derive(Debug)]
pub struct ThreadLocalStringPool<'a> {
    global: &'a StringPool,
    local_strings: HashMap<u64, StringBucket, IdentityBuild>,
}

impl StringPool {
    #[inline]
    pub fn new() -> Result<Self, AllocError> {
        Ok(Self {
            data_buffer: GrowableAtomicBump::with_capacity_and_aligned(2 * MEGABYTE, 32)?,

            interned_strings: DashMap::with_hasher(IdentityBuild),
        })
    }

    /// Create a per-worker interner.
    ///
    /// Keep one of these around for the lifetime of a compiler worker
    /// instead of constructing one for every string operation.
    #[inline]
    pub fn thread_local(&self) -> ThreadLocalStringPool<'_> {
        ThreadLocalStringPool {
            global: self,
            local_strings: HashMap::with_hasher(IdentityBuild),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.data_buffer.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.data_buffer.is_empty()
    }

    #[inline]
    pub fn intern(&self, s: &str) -> VmString {
        self.intern_bytes(s.as_bytes())
    }

    #[inline]
    pub fn intern_bytes(&self, bytes: &[u8]) -> VmString {
        let hash = Self::hash_bytes(bytes);
        self.intern_global(bytes, hash)
    }

    #[inline]
    pub fn intern_fmt(&self, args: fmt::Arguments<'_>) -> VmString {
        let mut writer = SmallVecWriter::<128>::new();

        fmt::write(&mut writer, args).expect("formatting failed");

        let hash = Self::hash_bytes(&writer.buf);

        self.intern_global(&writer.buf, hash)
    }

    #[inline]
    fn intern_global(&self, bytes: &[u8], hash: u64) -> VmString {
        match self.interned_strings.entry(hash) {
            DashEntry::Occupied(mut entry) => {
                let collision_list = entry.get();

                if let Some(vm_string) = Self::find_equal(collision_list, bytes) {
                    return vm_string;
                }

                let vm_string = self.allocate_global(bytes);

                entry.get_mut().push(vm_string);

                vm_string
            }

            DashEntry::Vacant(entry) => {
                let vm_string = self.allocate_global(bytes);

                let mut bucket = StringBucket::new();
                bucket.push(vm_string);

                entry.insert(bucket);

                vm_string
            }
        }
    }

    #[inline(always)]
    fn allocate_global(&self, bytes: &[u8]) -> VmString {
        let slice = self
            .data_buffer
            .alloc_many(bytes)
            .expect("Failed to allocate string slice");

        VmString {
            offset: slice.as_ptr(),
            length: bytes.len(),
        }
    }

    #[inline(never)]
    fn eq(a: &[u8], b: &[u8]) -> bool {
        if a.len() != b.len() {
            return false;
        }

        a.as_chunks::<8>()
            .0
            .iter()
            .zip(b.as_chunks::<8>().0.iter())
            .all(|(left, right)| left == right)
    }

    #[inline]
    fn find_equal(collision_list: &StringBucket, bytes: &[u8]) -> Option<VmString> {
        collision_list
            .iter()
            .find(|vm_string| Self::eq(vm_string.as_bytes(), bytes))
            .copied()
    }

    #[inline(always)]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut hash = FX_INIT;

        for &byte in bytes {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FX_PRIME);
        }

        hash
    }
}

impl ThreadLocalStringPool<'_> {
    pub fn intern(&mut self, s: &str) -> VmString {
        self.intern_bytes(s.as_bytes())
    }

    pub fn intern_bytes(&mut self, bytes: &[u8]) -> VmString {
        let hash = StringPool::hash_bytes(bytes);

        if let Some(collision_list) = self.local_strings.get(&hash)
            && let Some(vm_string) = StringPool::find_equal(collision_list, bytes)
        {
            return vm_string;
        }

        let vm_string = self.global.intern_global(bytes, hash);

        self.local_strings.entry(hash).or_default().push(vm_string);

        vm_string
    }

    pub fn intern_fmt(&mut self, args: fmt::Arguments<'_>) -> VmString {
        let mut writer = SmallVecWriter::<128>::new();

        fmt::write(&mut writer, args).expect("formatting failed");

        self.intern_bytes(&writer.buf)
    }

    pub fn reserve(&mut self, additional: usize) {
        self.local_strings.reserve(additional);
    }

    pub fn clear_local_cache(&mut self) {
        self.local_strings.clear();
    }
}

#[macro_export]
macro_rules! intern_fmt {
    ($pool:expr, $($arg:tt)*) => {
        $pool.intern_fmt(format_args!($($arg)*))
    };
}
