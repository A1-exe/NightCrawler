// The guest's file descriptors and file system.
//
// The guest reads host files, but its changes stay in memory: a fuzzed program
// cannot damage the host, and every run starts from the same files. Each file
// that the guest opens becomes a node. A map from paths to nodes shadows the
// host's directories and also records which host files the guest deleted.

use std::collections::{BTreeMap, HashMap};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::Arc;

use crate::emu::Emulator;

pub const ENOENT: i64 = 2;
pub const EINTR: i64 = 4;
pub const EBADF: i64 = 9;
pub const EAGAIN: i64 = 11;
pub const ENOMEM: i64 = 12;
pub const EACCES: i64 = 13;
pub const EEXIST: i64 = 17;
pub const ENODEV: i64 = 19;
pub const ENOTDIR: i64 = 20;
pub const EISDIR: i64 = 21;
pub const EINVAL: i64 = 22;
pub const EMFILE: i64 = 24;
pub const ENOTTY: i64 = 25;
pub const ENOSPC: i64 = 28;
pub const ESPIPE: i64 = 29;
pub const EPIPE: i64 = 32;
pub const EDEADLK: i64 = 35;
pub const ENAMETOOLONG: i64 = 36;
pub const ENOSYS: i64 = 38;
pub const ENOTEMPTY: i64 = 39;
pub const ETIMEDOUT: i64 = 110;
pub const ESRCH: i64 = 3;

// Flags of openat
pub const O_WRONLY: u32 = 0o1;
pub const O_ACCMODE: u32 = 0o3;
pub const O_CREAT: u32 = 0o100;
pub const O_EXCL: u32 = 0o200;
pub const O_TRUNC: u32 = 0o1000;
pub const O_APPEND: u32 = 0o2000;
pub const O_NONBLOCK: u32 = 0o4000;
pub const O_DIRECTORY: u32 = 0o200000;
pub const O_CLOEXEC: u32 = 0o2000000;
pub const O_TMPFILE: u32 = 0o20000000 | O_DIRECTORY;

const S_IFIFO: u32 = 0o010000;
const S_IFCHR: u32 = 0o020000;
const S_IFDIR: u32 = 0o040000;
const S_IFREG: u32 = 0o100000;
const S_IFMT: u32 = 0o170000;

pub const AT_FDCWD: i32 = -100;

const MAX_DESCRIPTORS: usize = 1024;

// Limit for all data that the guest writes, so that no guest can exhaust the host
const MAX_WRITTEN: usize = 256 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    // Standard input that the fuzzer supplies
    FuzzInput,
    // Standard input of the host process
    HostInput,
    Stdout,
    Stderr,
    // File in the node table
    Disk,
    Directory,
    // Ends of a pipe, whose node holds the bytes in transit
    PipeReader,
    PipeWriter,
    Null,
    Zero,
    Random,
}

// An open file. Duplicated descriptors share one, and with it the cursor.
#[derive(Debug, Clone, Copy)]
pub struct File {
    pub r#type: FileType,
    pub node: u64,
    pub offset: usize,
    // Access mode, O_APPEND and O_NONBLOCK
    pub flags: u32,
    // Number of descriptors that refer to this file
    references: usize,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub data: Arc<Vec<u8>>,
    pub mode: u32,
    // Host path under which the guest first opened it
    pub path: String,
}

// What stat reports about a file
pub struct Status {
    pub device: u64,
    pub inode: u64,
    pub mode: u32,
    pub size: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Files {
    // Open file that each descriptor refers to
    descriptors: Vec<Option<usize>>,
    open: Vec<File>,

    nodes: HashMap<u64, Node>,
    // Nodes by host path. None marks a file that the guest deleted.
    paths: BTreeMap<String, Option<u64>>,
    next_node: u64,
    written: usize,
    // Whether the nodes or paths may differ from the snapshot's
    changed: bool,

    // Bytes that FileType::FuzzInput returns
    pub input: Arc<Vec<u8>>,
    // File that holds the input of the fuzzer instead
    pub input_node: Option<u64>,
}

type Result<T> = std::result::Result<T, i64>;

pub fn host_error(e: std::io::Error) -> i64 {
    e.raw_os_error().unwrap_or(EINVAL as i32) as i64
}

// Resolve "." and ".." in an absolute path
fn normalize(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => { parts.pop(); }
            part => parts.push(part),
        }
    }
    format!("/{}", parts.join("/"))
}

fn parent(path: &str) -> &str {
    match path.rfind('/') {
        Some(0) | None => "/",
        Some(at) => &path[..at],
    }
}

impl Files {
    pub fn new(stdin: FileType) -> Self {
        let mut files = Self { next_node: 1 << 40, ..Self::default() };
        for (kind, flags) in [(stdin, 0), (FileType::Stdout, O_WRONLY), (FileType::Stderr, O_WRONLY)] {
            let _ = files.add(kind, 0, flags);
        }
        files
    }

    // Return to the state of `other`, which this table started as
    pub fn reset(&mut self, other: &Self) {
        self.descriptors.clone_from(&other.descriptors);
        self.open.clone_from(&other.open);
        if self.changed {
            self.nodes.clone_from(&other.nodes);
            self.paths.clone_from(&other.paths);
            self.next_node = other.next_node;
            self.written = other.written;
            self.changed = false;
        }
    }

    // Open a file under the lowest free descriptor, as POSIX requires
    pub fn add(&mut self, r#type: FileType, node: u64, flags: u32) -> Result<i64> {
        let file = File { r#type, node, offset: 0, flags, references: 0 };
        let slot = match self.open.iter().position(|f| f.references == 0) {
            Some(slot) => {
                self.open[slot] = file;
                slot
            }
            None => {
                self.open.push(file);
                self.open.len() - 1
            }
        };
        self.link(slot, 0)
    }

    // Point the lowest free descriptor from `lowest` on at an open file
    fn link(&mut self, slot: usize, lowest: usize) -> Result<i64> {
        let fd = (lowest..MAX_DESCRIPTORS)
            .find(|&fd| self.descriptors.get(fd).is_none_or(|d| d.is_none()))
            .ok_or(EMFILE)?;
        if fd >= self.descriptors.len() {
            self.descriptors.resize(fd + 1, None);
        }
        self.descriptors[fd] = Some(slot);
        self.open[slot].references += 1;
        Ok(fd as i64)
    }

    fn slot(&self, fd: i32) -> Result<usize> {
        usize::try_from(fd).ok().and_then(|fd| *self.descriptors.get(fd)?).ok_or(EBADF)
    }

    pub fn get(&self, fd: i32) -> Result<&File> {
        Ok(&self.open[self.slot(fd)?])
    }

    pub fn get_mut(&mut self, fd: i32) -> Result<&mut File> {
        let slot = self.slot(fd)?;
        Ok(&mut self.open[slot])
    }

    // Returns the pipe whose end disappeared, if any
    pub fn close(&mut self, fd: i32) -> Result<Option<u64>> {
        let slot = self.slot(fd)?;
        self.descriptors[fd as usize] = None;
        let file = &mut self.open[slot];
        file.references -= 1;
        let pipe = matches!(file.r#type, FileType::PipeReader | FileType::PipeWriter);
        Ok((pipe && file.references == 0).then_some(file.node))
    }

    pub fn duplicate(&mut self, fd: i32, lowest: usize) -> Result<i64> {
        let slot = self.slot(fd)?;
        self.link(slot, lowest)
    }

    // dup3
    pub fn duplicate_to(&mut self, fd: i32, target: i32) -> Result<i64> {
        let slot = self.slot(fd)?;
        if fd == target { return Err(EINVAL); }
        if !(0..MAX_DESCRIPTORS as i32).contains(&target) { return Err(EBADF); }
        let _ = self.close(target);
        self.link(slot, target as usize)
    }

    fn create(&mut self, mode: u32, data: Vec<u8>, path: &str) -> u64 {
        self.changed = true;
        let node = self.next_node;
        self.next_node += 1;
        self.nodes.insert(node, Node { data: Arc::new(data), mode, path: path.to_string() });
        node
    }

    pub fn node(&self, node: u64) -> &Node {
        &self.nodes[&node]
    }

    // Find the node of a host path, and read the file on its first use
    fn lookup(&mut self, path: &str) -> Result<u64> {
        if let Some(entry) = self.paths.get(path) {
            return entry.ok_or(ENOENT);
        }
        let meta = std::fs::metadata(path).map_err(host_error)?;
        let data = if meta.is_dir() {
            Vec::new()
        } else if meta.is_file() {
            std::fs::read(path).map_err(host_error)?
        } else {
            return Err(EACCES); // A device may never reach an end of file
        };
        // Hard links share a node
        let node = meta.ino();
        self.changed = true;
        self.nodes.entry(node).or_insert(Node { data: Arc::new(data), mode: meta.mode(), path: path.to_string() });
        self.paths.insert(path.to_string(), Some(node));
        Ok(node)
    }

    // Whether this path leads to the input of the fuzzer
    pub fn is_input(&self, path: &str) -> bool {
        self.input_node.is_some() && self.paths.get(path) == Some(&self.input_node)
    }

    pub fn exists(&self, path: &str) -> bool {
        self.paths.get(path).map_or_else(|| Path::new(path).exists(), |entry| entry.is_some())
    }

    pub fn stat(&self, path: &str) -> Result<Status> {
        match self.paths.get(path) {
            Some(None) => Err(ENOENT),
            Some(&Some(node)) => Ok(self.stat_node(node)),
            None => {
                let meta = std::fs::metadata(path).map_err(host_error)?;
                Ok(Status { device: 1, inode: meta.ino(), mode: meta.mode(), size: meta.len() })
            }
        }
    }

    fn stat_node(&self, node: u64) -> Status {
        let entry = self.node(node);
        Status { device: 1, inode: node, mode: entry.mode, size: entry.data.len() as u64 }
    }

    pub fn stat_open(&self, fd: i32) -> Result<Status> {
        let slot = self.slot(fd)?;
        let file = &self.open[slot];
        Ok(match file.r#type {
            FileType::Disk | FileType::Directory => self.stat_node(file.node),
            FileType::Null | FileType::Zero | FileType::Random => {
                Status { device: 3, inode: file.r#type as u64, mode: S_IFCHR | 0o666, size: 0 }
            }
            _ => Status { device: 2, inode: slot as u64 + 1, mode: S_IFIFO | 0o600, size: 0 },
        })
    }

    pub fn open(&mut self, path: &str, flags: u32, mode: u32) -> Result<i64> {
        let kept = flags & (O_ACCMODE | O_APPEND | O_NONBLOCK);
        let writing = flags & O_ACCMODE != 0;
        match path {
            "/dev/null" => return self.add(FileType::Null, 0, kept),
            "/dev/zero" => return self.add(FileType::Zero, 0, kept),
            "/dev/random" | "/dev/urandom" => return self.add(FileType::Random, 0, kept),
            _ => {}
        }
        if flags & O_TMPFILE == O_TMPFILE {
            let node = self.create(S_IFREG | mode & 0o777, Vec::new(), path);
            return self.add(FileType::Disk, node, kept);
        }
        let node = match self.lookup(path) {
            Ok(_) if flags & (O_CREAT | O_EXCL) == O_CREAT | O_EXCL => return Err(EEXIST),
            Ok(node) => node,
            Err(ENOENT) if flags & O_CREAT != 0 => {
                if self.stat(parent(path))?.mode & S_IFMT != S_IFDIR { return Err(ENOTDIR); }
                let node = self.create(S_IFREG | mode & 0o777, Vec::new(), path);
                self.paths.insert(path.to_string(), Some(node));
                node
            }
            Err(e) => return Err(e),
        };
        if self.node(node).mode & S_IFMT == S_IFDIR {
            if writing { return Err(EISDIR); }
            return self.add(FileType::Directory, node, kept);
        }
        if flags & O_DIRECTORY != 0 { return Err(ENOTDIR); }
        if writing && flags & O_TRUNC != 0 { self.resize(node, 0)?; }
        self.add(FileType::Disk, node, kept)
    }

    // Open a file that exists only for this descriptor
    pub fn open_virtual(&mut self, contents: Vec<u8>) -> Result<i64> {
        let node = self.create(S_IFREG | 0o444, contents, "");
        self.add(FileType::Disk, node, 0)
    }

    // Create an empty file for the input of the fuzzer. It hides any file of the
    // host at the same path.
    pub fn create_input(&mut self, path: &str) {
        let node = self.create(S_IFREG | 0o644, Vec::new(), path);
        self.paths.insert(path.to_string(), Some(node));
        self.input_node = Some(node);
    }

    // The contents of that file. Every case replaces them, so a reset may leave
    // them alone.
    pub fn input_file(&mut self) -> &mut Arc<Vec<u8>> {
        let node = self.input_node.expect("the harness created the file");
        &mut self.nodes.get_mut(&node).unwrap().data
    }

    pub fn pipe(&mut self, flags: u32) -> Result<(i64, i64)> {
        let node = self.create(S_IFIFO | 0o600, Vec::new(), "");
        let reader = self.add(FileType::PipeReader, node, flags & O_NONBLOCK)?;
        let writer = self.add(FileType::PipeWriter, node, flags & O_NONBLOCK | O_WRONLY)?;
        Ok((reader, writer))
    }

    // Whether any descriptor still refers to this end of the pipe
    pub fn pipe_has(&self, node: u64, end: FileType) -> bool {
        self.open.iter().any(|f| f.references > 0 && f.r#type == end && f.node == node)
    }

    // Take up to `count` bytes out of a pipe
    pub fn drain(&mut self, node: u64, count: usize) {
        self.changed = true;
        let data = Arc::make_mut(&mut self.nodes.get_mut(&node).unwrap().data);
        data.drain(..count);
    }

    // Write at `offset`, or at the end, and fill any gap with zeros
    pub fn write_node(&mut self, node: u64, offset: Option<usize>, bytes: &[u8]) -> Result<usize> {
        self.written += bytes.len();
        if self.written > MAX_WRITTEN { return Err(ENOSPC); }
        self.changed = true;
        let data = Arc::make_mut(&mut self.nodes.get_mut(&node).unwrap().data);
        let start = offset.unwrap_or(data.len());
        let end = start.checked_add(bytes.len()).filter(|&end| end <= MAX_WRITTEN).ok_or(ENOSPC)?;
        if end > data.len() { data.resize(end, 0); }
        data[start..end].copy_from_slice(bytes);
        Ok(end)
    }

    pub fn resize(&mut self, node: u64, size: usize) -> Result<()> {
        if size > MAX_WRITTEN { return Err(ENOSPC); }
        self.changed = true;
        Arc::make_mut(&mut self.nodes.get_mut(&node).unwrap().data).resize(size, 0);
        Ok(())
    }

    pub fn make_directory(&mut self, path: &str, mode: u32) -> Result<()> {
        if self.exists(path) { return Err(EEXIST); }
        if self.stat(parent(path))?.mode & S_IFMT != S_IFDIR { return Err(ENOTDIR); }
        let node = self.create(S_IFDIR | mode & 0o777, Vec::new(), path);
        self.paths.insert(path.to_string(), Some(node));
        Ok(())
    }

    pub fn remove(&mut self, path: &str, directory: bool) -> Result<()> {
        let is_dir = self.stat(path)?.mode & S_IFMT == S_IFDIR;
        match (is_dir, directory) {
            (true, false) => return Err(EISDIR),
            (false, true) => return Err(ENOTDIR),
            (true, true) if !self.list(path)?.is_empty() => return Err(ENOTEMPTY),
            _ => {}
        }
        self.changed = true;
        self.paths.insert(path.to_string(), None);
        Ok(())
    }

    pub fn rename(&mut self, from: &str, to: &str) -> Result<()> {
        let node = self.lookup(from)?;
        if self.stat(parent(to))?.mode & S_IFMT != S_IFDIR { return Err(ENOTDIR); }
        if self.node(node).mode & S_IFMT == S_IFDIR {
            // A host directory would need a copy of its whole tree
            return Err(EACCES);
        }
        if from == to { return Ok(()); }
        if self.exists(to) { self.remove(to, false)?; }
        self.changed = true;
        self.paths.insert(to.to_string(), Some(node));
        self.paths.insert(from.to_string(), None);
        Ok(())
    }

    pub fn change_mode(&mut self, node: u64, mode: u32) {
        self.changed = true;
        let entry = self.nodes.get_mut(&node).unwrap();
        entry.mode = entry.mode & S_IFMT | mode & 0o7777;
    }

    pub fn find(&mut self, path: &str) -> Result<u64> {
        self.lookup(path)
    }

    // Names in a directory with their inode and mode, in a fixed order
    fn list(&self, path: &str) -> Result<BTreeMap<String, (u64, u32)>> {
        let mut names = BTreeMap::new();
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                if let Ok(meta) = entry.metadata() {
                    names.insert(entry.file_name().to_string_lossy().into_owned(), (meta.ino(), meta.mode()));
                }
            }
        }
        for (full, entry) in &self.paths {
            if parent(full) != path || full == "/" { continue; }
            let name = full.rsplit('/').next().unwrap().to_string();
            match entry {
                Some(node) => { names.insert(name, (*node, self.node(*node).mode)); }
                None => { names.remove(&name); }
            }
        }
        Ok(names)
    }

    // getdents64: directory entries from the cursor on, as the kernel packs them
    pub fn directory_entries(&mut self, fd: i32, limit: usize, big: bool) -> Result<Vec<u8>> {
        let file = *self.get(fd)?;
        if file.r#type != FileType::Directory { return Err(ENOTDIR); }
        let own = (file.node, S_IFDIR);
        let mut entries = vec![(".".to_string(), own), ("..".to_string(), own)];
        entries.extend(self.list(&self.node(file.node).path)?);

        let mut out = Vec::new();
        let mut cursor = file.offset;
        for (name, (inode, mode)) in entries.iter().skip(cursor) {
            let length = (19 + name.len() + 1).next_multiple_of(8);
            if out.len() + length > limit { break; }
            cursor += 1;
            let end = out.len() + length;
            for val in [*inode, cursor as u64] { out.extend(if big { val.to_be_bytes() } else { val.to_le_bytes() }); }
            out.extend(if big { (length as u16).to_be_bytes() } else { (length as u16).to_le_bytes() });
            out.push((mode >> 12) as u8); // d_type uses the file type bits of st_mode
            out.extend(name.as_bytes());
            out.resize(end, 0);
        }
        if out.is_empty() && cursor < entries.len() { return Err(EINVAL); }
        self.get_mut(fd)?.offset = cursor;
        Ok(out)
    }
}

impl Emulator {
    // Absolute host path of a path that the guest names relative to `directory`
    pub fn resolve(&self, directory: i32, path: &str) -> Result<String> {
        if path.is_empty() { return Err(ENOENT); }
        if path.starts_with('/') { return Ok(normalize(&self.host_path(path))); }
        let base = if directory == AT_FDCWD {
            self.directory.clone()
        } else {
            let file = self.files.get(directory)?;
            if file.r#type != FileType::Directory { return Err(ENOTDIR); }
            self.files.node(file.node).path.clone()
        };
        Ok(normalize(&format!("{base}/{path}")))
    }

    // Change the working directory, which exists only inside the guest
    pub fn change_directory(&mut self, path: &str) -> Result<()> {
        let path = self.resolve(AT_FDCWD, path)?;
        if self.files.stat(&path)?.mode & S_IFMT != S_IFDIR { return Err(ENOTDIR); }
        self.directory = path;
        Ok(())
    }
}
