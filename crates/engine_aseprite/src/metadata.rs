//! Typed user properties. Float bit patterns, signedness and extension namespaces survive reimport.
use super::{
    Error, Result,
    decode::{Budget, Reader},
};
use std::collections::BTreeMap;

#[derive(Debug, Default, PartialEq)]
pub struct UserData {
    pub text: Option<String>,
    pub color: Option<[u8; 4]>,
    /// Namespace zero contains author properties. Other keys refer to extension IDs.
    pub properties: BTreeMap<u32, BTreeMap<String, Property>>,
}
#[derive(Debug, PartialEq)]
pub enum Property {
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    Fixed(i32),
    F32(f32),
    F64(f64),
    Text(String),
    Point([i32; 2]),
    Size([i32; 2]),
    Rect([i32; 4]),
    Vector {
        element_type: u16,
        items: Vec<Property>,
    },
    Map(BTreeMap<String, Property>),
    Uuid([u8; 16]),
}
/// Decoded-memory charge per property entry: a fixed policy cost, never `size_of`, so user
/// data is accepted or refused identically on 32- and 64-bit targets. It covers the
/// in-memory entry on every target this builds for.
const PROPERTY_ENTRY_COST: usize = 56;
const _: () = assert!(std::mem::size_of::<(String, Property)>() <= PROPERTY_ENTRY_COST);
pub(crate) fn read_user(r: &mut Reader<'_>, budget: &mut Budget) -> Result<UserData> {
    let flags = r.u32()?;
    let text = if flags & 1 != 0 {
        Some(r.string()?)
    } else {
        None
    };
    let color = if flags & 2 != 0 {
        Some(r.array()?)
    } else {
        None
    };
    let mut properties = BTreeMap::new();
    if flags & 4 != 0 {
        let mut maps = r.sized(4)?;
        let count = maps.u32()?;
        if count > 65536 {
            return Err(Error::new("too many user property namespaces"));
        }
        for _ in 0..count {
            let key = maps.u32()?;
            if properties.insert(key, map(&mut maps, budget, 0)?).is_some() {
                return Err(Error::new("duplicate user property namespace"));
            }
        }
        maps.done()?;
    }
    Ok(UserData {
        text,
        color,
        properties,
    })
}
fn count(r: &mut Reader<'_>, budget: &mut Budget) -> Result<usize> {
    let n = r.u32()? as usize;
    if n > 65_536 {
        return Err(Error::new("too many user properties"));
    }
    // At most 65,536 entries, so the product cannot overflow.
    budget.charge(n * PROPERTY_ENTRY_COST)?;
    Ok(n)
}
fn map(r: &mut Reader<'_>, budget: &mut Budget, depth: u16) -> Result<BTreeMap<String, Property>> {
    let n = count(r, budget)?;
    let mut out = BTreeMap::new();
    for _ in 0..n {
        let name = r.string()?;
        let ty = r.u16()?;
        let v = value(r, budget, ty, depth)?;
        if out.insert(name, v).is_some() {
            return Err(Error::new("duplicate user property name"));
        }
    }
    Ok(out)
}
fn value(r: &mut Reader<'_>, budget: &mut Budget, ty: u16, depth: u16) -> Result<Property> {
    if depth >= 128 {
        return Err(Error::new("user property nesting exceeds 128 levels"));
    }
    Ok(match ty {
        1 => Property::Bool(r.u8()? != 0),
        2 => Property::I8(i8::from_le_bytes(r.array()?)),
        3 => Property::U8(r.u8()?),
        4 => Property::I16(i16::from_le_bytes(r.array()?)),
        5 => Property::U16(r.u16()?),
        6 => Property::I32(r.i32()?),
        7 => Property::U32(r.u32()?),
        8 => Property::I64(i64::from_le_bytes(r.array()?)),
        9 => Property::U64(u64::from_le_bytes(r.array()?)),
        10 => Property::Fixed(r.i32()?),
        11 => Property::F32(f32::from_le_bytes(r.array()?)),
        12 => Property::F64(f64::from_le_bytes(r.array()?)),
        13 => Property::Text(r.string()?),
        14 => Property::Point([r.i32()?, r.i32()?]),
        15 => Property::Size([r.i32()?, r.i32()?]),
        16 => Property::Rect([r.i32()?, r.i32()?, r.i32()?, r.i32()?]),
        17 => {
            let n = count(r, budget)?;
            let element_type = r.u16()?;
            let mut items = Vec::new();
            for _ in 0..n {
                let ty = if element_type == 0 {
                    r.u16()?
                } else {
                    element_type
                };
                items.push(value(r, budget, ty, depth + 1)?)
            }
            Property::Vector {
                element_type,
                items,
            }
        }
        18 => Property::Map(map(r, budget, depth + 1)?),
        19 => Property::Uuid(r.array()?),
        _ => return Err(Error::new("unknown user property type")),
    })
}
