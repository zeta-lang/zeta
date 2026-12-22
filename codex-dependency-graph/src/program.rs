use std::collections::HashMap;

use ir::{ast::Attribute, hir::StrId, span::SourceSpan};
use zetaruntime::string_pool::StringPool;

use crate::{
    checks::intrinsics::{INTRINSICS, IntrinsicKind},
    graph_resolver::GraphAccess,
    impl_head::ImplSlot,
    nodes::ItemKey,
};

pub trait ProgramAccess<'a>: GraphAccess<'a> {
    fn find_func_body_of(&self, function_signature: ItemKey) -> Option<ItemKey>;

    /// The functions declared inside of an interface or inside of an implementation of a struct or an interface.
    fn find_methods(&self, container: ItemKey) -> Vec<ItemKey>;

    fn find_impls_in(&self, slot: ImplSlot) -> Vec<ItemKey>;

    fn blanket_impls(&self) -> Vec<ItemKey>;

    fn find_interface_by_name(&self, _name: StrId) -> Option<ItemKey> {
        None
    }
}

/// Items the compiler gives meaning to, found by the `#[lang(name)]` attribute on their
/// declaration and handed to the environment.
///
/// ```text
/// #[lang(range)]
/// struct Range<T> { start: T, end: T }
///
/// #[lang(range_inclusive)]
/// struct RangeInclusive<T> { start: T, end: T }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LangItems {
    /// `a..<b`
    pub range: Option<ItemKey>,
    /// `a..b`
    pub range_inclusive: Option<ItemKey>,
}

impl LangItems {
    pub const RANGE: &'static str = "range";
    pub const RANGE_INCLUSIVE: &'static str = "range_inclusive";

    pub const KNOWN: [&'static str; 2] = [Self::RANGE, Self::RANGE_INCLUSIVE];

    pub fn record(&mut self, name: &str, item: ItemKey) -> Result<(), LangProblem> {
        let slot = match name {
            Self::RANGE => &mut self.range,
            Self::RANGE_INCLUSIVE => &mut self.range_inclusive,
            _ => return Err(LangProblem::Unknown),
        };
        match slot {
            Some(first) => Err(LangProblem::Duplicate { first: *first }),
            None => {
                *slot = Some(item);
                Ok(())
            }
        }
    }

    pub fn collect<'a>(
        declared: impl IntoIterator<Item = (StrId, ItemKey, SourceSpan<'a>)>,
    ) -> (Self, Vec<LangDiag<'a>>) {
        let mut lang = Self::default();
        let mut diags = Vec::new();
        for (name, item, span) in declared {
            if let Err(problem) = lang.record(name.as_str(), item) {
                diags.push(LangDiag {
                    item,
                    span,
                    name,
                    problem,
                });
            }
        }
        (lang, diags)
    }
}

/// Why a `#[lang(..)]` attribute was not honoured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LangProblem {
    Unknown,
    Duplicate { first: ItemKey },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LangDiag<'a> {
    pub item: ItemKey,
    pub span: SourceSpan<'a>,
    pub name: StrId,
    pub problem: LangProblem,
}

pub fn lang_name(attrs: &[ir::ast::Attribute<'_, '_>]) -> Option<StrId> {
    use ir::ast::AttrArg;
    attrs
        .iter()
        .find(|a| a.name.as_str() == "lang")
        .and_then(|a| match a.args {
            [AttrArg::Ident(name) | AttrArg::Str(name)] => Some(*name),
            _ => None,
        })
}

pub fn is_known(attrs: &[Attribute<'_, '_>]) -> bool {
    attrs.iter().any(|a| a.name.as_str() == "known")
}

const TUPLE_FIELDS: usize = 16;

pub struct Names {
    pub len: StrId,
    pub cap: StrId,
    tuple_fields: Vec<StrId>,
    intrinsics: HashMap<StrId, IntrinsicKind>,
}

impl Names {
    pub fn new(pool: &StringPool) -> Self {
        let id = |s: &str| StrId(pool.intern(s));
        Self {
            len: id("len"),
            cap: id("cap"),
            tuple_fields: (0..TUPLE_FIELDS).map(|i| id(&i.to_string())).collect(),
            intrinsics: INTRINSICS.iter().map(|i| (id(i.name), i.kind)).collect(),
        }
    }

    pub fn tuple_index(&self, name: StrId) -> Option<usize> {
        self.tuple_fields.iter().position(|&f| f == name)
    }

    pub fn get_intrinsic(&self, name: StrId) -> Option<IntrinsicKind> {
        self.intrinsics.get(&name).copied()
    }
}

#[cfg(test)]
mod tests {
    use ir::{
        ast::{AttrArg, Attribute},
        span::SourceSpan,
    };

    use super::*;
    use crate::{
        graph_resolver::tests::s,
        nodes::{ItemId, ItemRole, ModuleId},
    };

    fn attr(name: &'static str, args: &'static [AttrArg<'static>]) -> Attribute<'static, 'static> {
        Attribute {
            name: s(name),
            args,
            span: SourceSpan::default(),
        }
    }

    fn item(n: u32) -> ItemKey {
        ItemKey {
            module: ModuleId(0),
            item: ItemId(n),
            role: ItemRole::Type,
        }
    }

    #[test]
    fn a_lang_attribute_names_the_item() {
        let range = s("range");
        let args: &'static [AttrArg<'static>] = Box::leak(Box::new([AttrArg::Ident(range)]));
        let strs: &'static [AttrArg<'static>] = Box::leak(Box::new([AttrArg::Str(range)]));
        assert_eq!(
            lang_name(&[attr("inline", &[]), attr("lang", args)]),
            Some(range)
        );
        assert_eq!(lang_name(&[attr("lang", strs)]), Some(range));
        assert_eq!(lang_name(&[attr("lang", &[])]), None, "needs a name");
        assert_eq!(lang_name(&[attr("inline", args)]), None, "only `lang`");
        assert_eq!(lang_name(&[]), None);
    }

    #[test]
    fn lang_items_are_recorded_by_name_first_one_winning() {
        let mut lang = LangItems::default();
        assert_eq!(lang.record(LangItems::RANGE, item(1)), Ok(()));
        assert_eq!(
            lang.record(LangItems::RANGE, item(2)),
            Err(LangProblem::Duplicate { first: item(1) }),
            "the first claim stands"
        );
        assert_eq!(lang.record(LangItems::RANGE_INCLUSIVE, item(3)), Ok(()));
        assert_eq!(
            lang.record("rnage", item(4)),
            Err(LangProblem::Unknown),
            "a typo"
        );
        assert_eq!(
            lang,
            LangItems {
                range: Some(item(1)),
                range_inclusive: Some(item(3))
            }
        );
    }

    #[test]
    fn collecting_reports_every_attribute_that_was_not_honoured() {
        let at = |n: u32| (s("range"), item(n), SourceSpan::default());
        let (lang, diags) = LangItems::collect([
            at(1),
            at(2),
            (s("rnage"), item(3), SourceSpan::default()),
            (s("range_inclusive"), item(4), SourceSpan::default()),
        ]);
        assert_eq!(lang.range, Some(item(1)));
        assert_eq!(lang.range_inclusive, Some(item(4)));
        let got: Vec<_> = diags.iter().map(|d| (d.item, d.problem)).collect();
        assert_eq!(
            got,
            vec![
                (item(2), LangProblem::Duplicate { first: item(1) }),
                (item(3), LangProblem::Unknown)
            ]
        );
    }
}
