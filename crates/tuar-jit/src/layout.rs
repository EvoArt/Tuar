//! Where the parts of runtime values are in memory, for field reads in compiled code
//! (`codegen::inline_field`). Rust does not promise a layout, so it is worked out once from values
//! made for it, and checked; if anything is not as assumed, `layout()` is `None` and every read
//! is a call (`rt::jit_field`).
use std::cell::RefCell;
use std::rc::Rc;
use tuar_vm::value::{ArrData, Array, StructVal, Value};

/// Offsets in bytes. An `Rc` is a word `w`; what it points to is at `w + rc`, its strong count
/// at `w`.
#[derive(Debug)]
pub struct Layout {
    pub value: i32,
    /// The payload in a `Value` of each variant.
    pub int: i32,
    pub float: i32,
    pub bool: i32,
    pub arr: i32,
    pub tuple: i32,
    pub named: i32,
    pub closure: i32,
    pub strct: i32,
    pub mstruct: i32,
    /// `Rc` word to its value, one for every type here.
    pub rc: i32,
    /// The data pointer in a `Vec`.
    pub vec_ptr: i32,
    /// In a `StructVal`, the (elements) `Vec` of its fields; in a `RefCell<StructVal>`, the
    /// `StructVal` and the borrow count (negative while it is written).
    pub fields: i32,
    pub cell_value: i32,
    pub cell_borrow: i32,
    pub named_vec: i32,
    pub closure_vec: i32,
    pub dims: i32,
    /// In an `Array`, the word that tells its element type, and its value for Float64, Int64, Bool.
    pub tag: i32,
    pub tags: [i64; 3],
    pub data_ptr: [i32; 3],
}

fn addr<T: ?Sized>(x: &T) -> usize {
    x as *const T as *const u8 as usize
}

/// The word at `x` + `off`.
///
/// # Safety
/// Within an object whose word there is initialised.
unsafe fn word<T>(x: &T, off: usize) -> u64 {
    // SAFETY: (caller)
    unsafe { std::ptr::read_volatile((addr(x) + off) as *const u64) }
}

pub fn layout() -> Option<&'static Layout> {
    static L: std::sync::OnceLock<Option<Layout>> = std::sync::OnceLock::new();
    L.get_or_init(probe).as_ref()
}

fn probe() -> Option<Layout> {
    if std::mem::size_of::<usize>() != 8 {
        return None;
    }
    let off = |v: &Value, p: usize| i32::try_from(p - addr(v)).ok();
    macro_rules! at {
        ($v:expr, $p:pat => $x:ident) => {{
            let v = &$v;
            let $p = v else { return None };
            off(v, addr($x))?
        }};
    }
    // an `Rc` is one word: the address of its counts, `rc` bytes before the value
    fn rc_off<T>(r: &Rc<T>) -> Option<i32> {
        if std::mem::size_of::<Rc<T>>() != 8 {
            return None;
        }
        // SAFETY: the one word of an `Rc`
        let w = unsafe { word(r, 0) };
        let d = (Rc::as_ptr(r) as *const u8 as u64).checked_sub(w)?;
        // SAFETY: the strong count, checked to follow the number of references
        let n = || unsafe { std::ptr::read_volatile(w as *const u64) };
        if d != 16 || n() != Rc::strong_count(r) as u64 {
            return None;
        }
        let r2 = r.clone();
        let two = n() == Rc::strong_count(&r2) as u64;
        (two && Rc::strong_count(r) >= 2).then_some(d as i32)
    }
    let arr_rc = |a: Array| Rc::new(a);
    let f = arr_rc(Array { dims: vec![3], data: ArrData::F64(vec![1.0, 2.0, 3.0]) });
    let i = arr_rc(Array { dims: vec![2, 1], data: ArrData::I64(vec![1, 2]) });
    let b = arr_rc(Array { dims: vec![1], data: ArrData::Bool(vec![true]) });
    let e = arr_rc(Array { dims: vec![0], data: ArrData::F64(Vec::new()) });
    let st = Rc::new(StructVal { def: 7, fields: vec![Value::Int(1), Value::Nothing] });
    let cell = Rc::new(RefCell::new(StructVal { def: 7, fields: vec![Value::Int(1)] }));
    let tup = Rc::new(vec![Value::Int(5), Value::Int(6)]);
    let nt: Rc<(Vec<tuar_vm::value::Sym>, Vec<Value>)> = Rc::new((vec![Rc::from("a")], vec![Value::Int(5)]));
    let rc = rc_off(&f)?;
    if rc_off(&st)? != rc || rc_off(&cell)? != rc || rc_off(&tup)? != rc || rc_off(&nt)? != rc {
        return None;
    }
    // the word of a `Vec` that is its data pointer, the same one in every `Vec`
    fn vec_word<T>(v: &Vec<T>) -> Vec<usize> {
        // SAFETY: a `Vec` is three words
        (0..3).filter(|k| unsafe { word(v, 8 * k) } == v.as_ptr() as u64).collect()
    }
    if std::mem::size_of::<Vec<Value>>() != 24 || std::mem::size_of::<Vec<f64>>() != 24 || std::mem::size_of::<Vec<usize>>() != 24 {
        return None;
    }
    let [vp] = vec_word(&tup)[..] else { return None };
    let ok = |w: Vec<usize>| w.contains(&vp);
    if !ok(vec_word(&nt.1)) || !ok(vec_word(&st.fields)) || !ok(vec_word(&f.dims)) || !ok(vec_word(&vec![0f64; 5])) || !ok(vec_word(&vec![0i64; 5])) || !ok(vec_word(&vec![true; 5])) {
        return None;
    }
    let vec_ptr = 8 * vp as i32;
    // the element type of an array
    let size = std::mem::size_of::<ArrData>();
    if size % 8 != 0 {
        return None;
    }
    let any = Array { dims: vec![1], data: ArrData::Any(tuar_vm::value::AnyVec::default()) };
    let anys = Array { dims: vec![1], data: ArrData::Any(vec![Value::Nothing; 3].into()) };
    let i0 = Array { dims: vec![0], data: ArrData::I64(Vec::new()) };
    let b0 = Array { dims: vec![0], data: ArrData::Bool(Vec::with_capacity(9)) };
    let mut tag = None;
    for k in 0..size / 8 {
        // (a shorter variant may leave a word of the enum unset: read as memory, not as a value)
        let w = |a: &Array| {
            let mut x = [0u64; 1];
            // SAFETY: within the enum; copied as bytes
            unsafe { std::ptr::copy_nonoverlapping((addr(&a.data) + 8 * k) as *const u8, x.as_mut_ptr() as *mut u8, 8) };
            x[0]
        };
        let (tf, ti, tb) = (w(&f), w(&i), w(&b));
        if w(&e) == tf && w(&i0) == ti && w(&b0) == tb && tf != ti && tf != tb && ti != tb && ![tf, ti, tb].contains(&w(&any)) && ![tf, ti, tb].contains(&w(&anys)) {
            tag = Some((k, [tf as i64, ti as i64, tb as i64]));
            break;
        }
    }
    let (k, tags) = tag?;
    let data_at = |a: &Array| {
        let v = match &a.data {
            ArrData::F64(v) => addr(v),
            ArrData::I64(v) => addr(v),
            ArrData::Bool(v) => addr(v),
            ArrData::Any(_) => return None,
            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
        };
        i32::try_from(v - addr(a)).ok().map(|o| o + vec_ptr)
    };
    // the borrow count of a `RefCell`: the word beside the value that a borrow changes
    let cell_value = i32::try_from(cell.as_ptr() as usize - addr(&*cell)).ok()?;
    let words = std::mem::size_of::<RefCell<StructVal>>() / 8;
    let inner = cell_value as usize / 8..(cell_value as usize + std::mem::size_of::<StructVal>()) / 8;
    let mut borrow = None;
    for k in (0..words).filter(|k| !inner.contains(k)) {
        // SAFETY: a word of the cell outside its value
        let w = || unsafe { word(&*cell, 8 * k) as i64 };
        let free = w();
        let shared = {
            let _g = cell.borrow();
            w()
        };
        let written = {
            let _g = cell.borrow_mut();
            w()
        };
        if (free, shared, written) == (0, 1, -1) {
            borrow = Some(8 * k as i32);
        }
    }
    let clo = {
        // (offsets only: no closure is needed)
        std::mem::offset_of!(tuar_vm::value::Closure, captures) as i32
    };
    let l = Layout {
        value: std::mem::size_of::<Value>() as i32,
        int: at!(Value::Int(3), Value::Int(x) => x),
        float: at!(Value::Float(3.0), Value::Float(x) => x),
        bool: at!(Value::Bool(true), Value::Bool(x) => x),
        arr: at!(Value::Arr(f.clone()), Value::Arr(x) => x),
        tuple: at!(Value::Tuple(tup.clone()), Value::Tuple(x) => x),
        named: at!(Value::NamedTuple(nt.clone()), Value::NamedTuple(x) => x),
        // (every `Rc` variant has its word in the same place: checked below)
        closure: at!(Value::Tuple(tup.clone()), Value::Tuple(x) => x),
        strct: at!(Value::Struct(st.clone()), Value::Struct(x) => x),
        mstruct: at!(Value::MStruct(cell.clone()), Value::MStruct(x) => x),
        rc,
        vec_ptr,
        fields: std::mem::offset_of!(StructVal, fields) as i32,
        cell_value,
        cell_borrow: borrow?,
        named_vec: (addr(&nt.1) - addr(&*nt)) as i32,
        closure_vec: clo,
        dims: std::mem::offset_of!(Array, dims) as i32,
        tag: (addr(&f.data) - addr(&*f)) as i32 + 8 * k as i32,
        tags,
        data_ptr: [data_at(&f)?, data_at(&i)?, data_at(&b)?],
    };
    if [l.tuple, l.named, l.strct, l.mstruct].iter().any(|o| *o != l.arr) {
        return None;
    }
    // read values the way compiled code does
    // SAFETY: the loads compiled code makes, on live values
    let ok = unsafe {
        let v = Value::Arr(i.clone());
        let ld = |p: u64, o: i32| *((p as i64 + o as i64) as *const u64);
        let a = ld(addr(&v) as u64, l.arr) + l.rc as u64;
        let dims = ld(a, l.dims + l.vec_ptr);
        let data = ld(a, l.data_ptr[1]);
        let m = Value::MStruct(cell.clone());
        let c = ld(addr(&m) as u64, l.mstruct) + l.rc as u64;
        let fs = ld(c, l.cell_value + l.fields + l.vec_ptr);
        ld(a, l.tag) as i64 == l.tags[1] && ld(dims, 0) == 2 && ld(dims, 8) == 1 && ld(data, 8) == 2 && ld(fs, l.int) == 1 && c == Rc::as_ptr(&cell) as *const u8 as u64
    };
    ok.then_some(l)
}

#[cfg(test)]
mod tests {
    #[test]
    fn layout_is_known() {
        // (compiled code works without it, but slowly: a new Rust version may need `probe` changed)
        assert!(super::layout().is_some());
    }
}
