use ir::{ast::PatternKind, hir::StrId, ir_hasher::FxHashMap};

use crate::{
    graph_type::GraphPrimitive,
    infer::{GraphTypeId, VarKind, View},
};

use super::{
    BodyInfer, GraphPattern, PAT_ORIGIN_BIT,
    diag::DiagKind,
    env::{AdtInfo, AdtShape, FieldInfo, ProgramBodyQueries, ValueRes},
    result::{LocalId, LocalKind},
};

/// State while checking the second and later alternatives of an or-pattern.
pub(crate) struct Rebind {
    /// The names the first alternative bound.
    names: FxHashMap<StrId, LocalId>,
    /// The ones this alternative has bound so far.
    seen: Vec<StrId>,
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_pattern(&mut self, p: &'a GraphPattern<'a>, expected: GraphTypeId) {
        let outer = std::mem::replace(
            &mut self.cursor,
            PAT_ORIGIN_BIT | self.index.get_pattern(p).0,
        );
        self.pattern_kind(p, expected);
        self.cursor = outer;
        self.set_pat_ty(p, expected);
    }

    fn pattern_kind(&mut self, p: &'a GraphPattern<'a>, expected: GraphTypeId) {
        match &p.kind {
            PatternKind::Wildcard => {}
            PatternKind::Ident(name, mutable) => self.bind(p, *name, *mutable, expected),
            PatternKind::Null => {
                let inner = self.infer_context.fresh_var(VarKind::General, self.cursor);
                let nullable = self.infer_context.make_nullable(inner);
                self.match_type(p, expected, nullable);
            }
            PatternKind::Number(_) => {
                let int = self.infer_context.fresh_int(self.cursor);
                self.match_peeled(p, expected, int);
            }
            PatternKind::String(_) => {
                let str_ty = self.infer_context.get_graph_primitive(GraphPrimitive::Str);
                self.match_peeled(p, expected, str_ty);
            }
            PatternKind::Boolean(_) => {
                let bool_ty = self.bool_ty();
                self.match_peeled(p, expected, bool_ty);
            }
            PatternKind::Tuple(items) => self.tuple_pattern(p, items, expected),
            PatternKind::Array(items) => self.array_pattern(p, items, expected),
            PatternKind::Struct { name, fields, .. } => {
                self.struct_pattern(p, *name, fields, expected)
            }
            PatternKind::EnumVariant { name, bindings, .. } => {
                self.variant_pattern(p, *name, bindings, expected)
            }
            PatternKind::Or(alternatives) => self.or_pattern(alternatives, expected),
        }
    }

    fn unwrap_nullable_binding(&mut self, ty: GraphTypeId) -> GraphTypeId {
        match self.infer_context.view(ty) {
            Some(View::Nullable(inner)) => inner,
            _ => ty,
        }
    }

    fn bind(&mut self, p: &'a GraphPattern<'a>, name: StrId, mutable: bool, ty: GraphTypeId) {
        let binding_ty = self.unwrap_nullable_binding(ty);
        let id = self.index.get_pattern(p);
        if let Some(rebind) = &mut self.rebind {
            match rebind.names.get(&name).copied() {
                Some(local) => {
                    rebind.seen.push(name);
                    let want = self.local_ty(local);
                    self.unify_at(p.span, want, binding_ty);
                    self.pat_locals.insert(id, local);
                }
                None => self.report(p.span, DiagKind::OrPatternBindings { name }),
            }
            return;
        }
        let local = self.declare(name, p.span, binding_ty, mutable, LocalKind::Pattern);
        self.pat_locals.insert(id, local);
    }

    fn or_pattern(&mut self, alternatives: &'a [GraphPattern<'a>], expected: GraphTypeId) {
        let Some((first, rest)) = alternatives.split_first() else {
            return;
        };
        let outer = self.rebind.take();
        self.check_pattern(first, expected);

        let mut bound = Vec::new();
        collect_bindings(first, &mut bound);
        let names: FxHashMap<StrId, LocalId> = bound
            .iter()
            .filter_map(|&n| self.lookup_local(n).map(|l| (n, l)))
            .collect();
        for alt in rest {
            self.rebind = Some(Rebind {
                names: names.clone(),
                seen: Vec::new(),
            });
            self.check_pattern(alt, expected);
            let rebind = self.rebind.take().expect("set above");
            for &name in &bound {
                if !rebind.seen.contains(&name) {
                    self.report(alt.span, DiagKind::OrPatternBindings { name });
                }
            }
        }
        self.rebind = outer;
    }

    fn match_type(
        &mut self,
        p: &'a GraphPattern<'a>,
        expected: GraphTypeId,
        pattern_ty: GraphTypeId,
    ) {
        if self.infer_context.unify(expected, pattern_ty).is_err() {
            self.report(
                p.span,
                DiagKind::PatternMismatch {
                    scrutinee: expected,
                },
            );
        }
    }

    fn match_peeled(
        &mut self,
        p: &'a GraphPattern<'a>,
        expected: GraphTypeId,
        pattern_ty: GraphTypeId,
    ) {
        let peeled = self.peel_refs(expected);
        self.match_type(p, peeled, pattern_ty);
    }

    fn tuple_pattern(
        &mut self,
        p: &'a GraphPattern<'a>,
        items: &'a [GraphPattern<'a>],
        expected: GraphTypeId,
    ) {
        let peeled = self.peel_refs(expected);
        if self.infer_context.as_var(peeled).is_some() {
            let elems: Vec<GraphTypeId> = items
                .iter()
                .map(|_| self.infer_context.fresh_var(VarKind::General, self.cursor))
                .collect();
            let tuple = self.infer_context.make_tuple(&elems);
            self.match_type(p, peeled, tuple);
        }
        match self.infer_context.view(peeled) {
            Some(View::Tuple(elems)) if elems.len() == items.len() => {
                for (item, &ty) in items.iter().zip(elems.iter()) {
                    self.check_pattern(item, ty);
                }
            }
            _ => self.mismatch_and_recover(p, expected, items),
        }
    }

    fn array_pattern(
        &mut self,
        p: &'a GraphPattern<'a>,
        items: &'a [GraphPattern<'a>],
        expected: GraphTypeId,
    ) {
        let peeled = self.peel_refs(expected);
        match self.infer_context.view(peeled) {
            Some(View::Array { inner, .. } | View::Slice(inner)) => {
                for item in items {
                    self.check_pattern(item, inner);
                }
            }
            _ => self.mismatch_and_recover(p, expected, items),
        }
    }

    fn mismatch_and_recover(
        &mut self,
        p: &'a GraphPattern<'a>,
        expected: GraphTypeId,
        items: &'a [GraphPattern<'a>],
    ) {
        self.require_known(expected, p.span);
        self.report(
            p.span,
            DiagKind::PatternMismatch {
                scrutinee: expected,
            },
        );
        let error = self.error_ty();
        for item in items {
            self.check_pattern(item, error);
        }
    }

    fn adt_of_scrutinee(
        &mut self,
        p: &'a GraphPattern<'a>,
        name: StrId,
        expected: GraphTypeId,
    ) -> Option<(crate::nodes::ItemKey, Vec<GraphTypeId>)> {
        let peeled = self.peel_refs(expected);
        if let Some(View::Adt { def, args }) = self.infer_context.view(peeled) {
            return Some((def, args.to_vec()));
        }
        if self.infer_context.as_var(peeled).is_some() {
            if let ValueRes::Adt(def) = self.body_queries.resolve_value(&[], name, p.span) {
                let info = self.body_queries.find_adt(def)?;
                let args = self.find_generic_args(&info.generics, &[], p.span, self.cursor);
                let tys = self.get_adt_type_args(&args);
                let ty = self.infer_context.make_adt(def, &tys);
                self.match_type(p, peeled, ty);
                return Some((def, tys));
            }
            self.report(p.span, DiagKind::TypeMustBeKnown);
            return None;
        }
        self.report(
            p.span,
            DiagKind::PatternMismatch {
                scrutinee: expected,
            },
        );
        None
    }

    fn struct_pattern(
        &mut self,
        p: &'a GraphPattern<'a>,
        name: StrId,
        fields: &'a [(StrId, GraphPattern<'a>)],
        expected: GraphTypeId,
    ) {
        let found = self
            .adt_of_scrutinee(p, name, expected)
            .and_then(|(def, args)| Some((self.body_queries.find_adt(def)?, args)));
        let Some((info, args)) = found else {
            return self.recover_fields(fields);
        };
        let Some(declared) = struct_like_fields(&info, name) else {
            self.report(
                p.span,
                DiagKind::UnknownVariant {
                    adt: info.def,
                    name,
                },
            );
            return self.recover_fields(fields);
        };
        let subst = self.adt_substitute(&info, &args);
        for (field_name, pattern) in fields {
            match declared.iter().find(|f| f.name == *field_name) {
                Some(field) => {
                    let ty = self.infer_context.instantiate(field.ty, &subst);
                    self.check_pattern(pattern, ty);
                }
                None => {
                    self.report(
                        pattern.span,
                        DiagKind::UnknownStructField {
                            adt: info.def,
                            field: *field_name,
                        },
                    );
                    let error = self.error_ty();
                    self.check_pattern(pattern, error);
                }
            }
        }
    }

    fn variant_pattern(
        &mut self,
        p: &'a GraphPattern<'a>,
        name: StrId,
        bindings: &'a [GraphPattern<'a>],
        expected: GraphTypeId,
    ) {
        let peeled = self.peel_refs(expected);
        let Some(View::Adt { def, args }) = self.infer_context.view(peeled) else {
            self.mismatch_and_recover(p, expected, bindings);
            return;
        };
        let Some(info) = self.body_queries.find_adt(def) else {
            return self.recover(bindings);
        };
        let AdtShape::Enum(variants) = &info.shape else {
            self.report(
                p.span,
                DiagKind::PatternMismatch {
                    scrutinee: expected,
                },
            );
            return self.recover(bindings);
        };
        let Some(variant) = variants.iter().find(|v| v.name == name) else {
            self.report(p.span, DiagKind::UnknownVariant { adt: def, name });
            return self.recover(bindings);
        };
        if variant.fields.len() != bindings.len() {
            self.report(
                p.span,
                DiagKind::WrongVariantArity {
                    expected: variant.fields.len(),
                    found: bindings.len(),
                },
            );
            return self.recover(bindings);
        }
        let subst = self.adt_substitute(&info, &args);
        for (binding, field) in bindings.iter().zip(&variant.fields) {
            let ty = self.infer_context.instantiate(field.ty, &subst);
            self.check_pattern(binding, ty);
        }
    }

    fn recover(&mut self, items: &'a [GraphPattern<'a>]) {
        let error = self.error_ty();
        for item in items {
            self.check_pattern(item, error);
        }
    }

    fn recover_fields(&mut self, fields: &'a [(StrId, GraphPattern<'a>)]) {
        let error = self.error_ty();
        for (_, pattern) in fields {
            self.check_pattern(pattern, error);
        }
    }
}

fn struct_like_fields<'x, 'bump>(
    info: &'x AdtInfo<'bump>,
    name: StrId,
) -> Option<&'x [FieldInfo<'bump>]> {
    match &info.shape {
        AdtShape::Struct(fields) => Some(fields),
        AdtShape::Enum(variants) => variants
            .iter()
            .find(|v| v.name == name)
            .map(|v| v.fields.as_slice()),
    }
}

/// The names `p` binds.
fn collect_bindings(p: &GraphPattern<'_>, out: &mut Vec<StrId>) {
    match &p.kind {
        PatternKind::Ident(name, _) => out.push(*name),
        PatternKind::Tuple(ps) | PatternKind::Array(ps) => {
            ps.iter().for_each(|q| collect_bindings(q, out))
        }
        // Every alternative binds the same names, so the first is enough
        PatternKind::Or(ps) => ps.first().iter().for_each(|q| collect_bindings(q, out)),
        PatternKind::Struct { fields, .. } => {
            fields.iter().for_each(|(_, q)| collect_bindings(q, out))
        }
        PatternKind::EnumVariant { bindings, .. } => {
            bindings.iter().for_each(|q| collect_bindings(q, out))
        }
        PatternKind::Number(_)
        | PatternKind::String(_)
        | PatternKind::Boolean(_)
        | PatternKind::Wildcard
        | PatternKind::Null => {}
    }
}
