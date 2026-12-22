use crate::graph_type::{Fill, GraphType, GraphTypeInterner, Hole, StableIds};

use super::{GenericArg, env::GenericLayout};

/// Replaces the parameters and receiver type an item's body mentions with the arguments of one instance.
pub struct Substituter<'e, 'bump> {
    it: &'e GraphTypeInterner<'bump>,
    ids: &'e dyn StableIds,
    layout: &'e GenericLayout,
    args: &'e [GenericArg<'bump>],
}

impl<'e, 'bump> Substituter<'e, 'bump> {
    pub fn new(
        it: &'e GraphTypeInterner<'bump>,
        ids: &'e dyn StableIds,
        layout: &'e GenericLayout,
        args: &'e [GenericArg<'bump>],
    ) -> Self {
        Self {
            it,
            ids,
            layout,
            args,
        }
    }

    pub fn ty(&self, ty: GraphType<'bump>) -> GraphType<'bump> {
        if !ty.has_generic_param() && !ty.has_receiver_ty() {
            return ty;
        }
        self.it.substitute(self.ids, ty, |hole| self.fill(hole))
    }

    pub fn arg(&self, arg: GenericArg<'bump>) -> GenericArg<'bump> {
        match arg {
            GenericArg::Type(t) => GenericArg::Type(self.ty(t)),
            GenericArg::Len(crate::graph_type::ArrayLength::Param { owner, index }) => self
                .layout
                .param_slot(owner, index)
                .and_then(|slot| self.args.get(slot).copied())
                .filter(|a| matches!(a, GenericArg::Len(_)))
                .unwrap_or(arg),
            GenericArg::Len(_) => arg,
        }
    }

    fn fill(&self, hole: Hole) -> Option<Fill<'bump>> {
        match hole {
            Hole::Param { owner, index } => {
                let slot = self.layout.param_slot(owner, index)?;
                self.args.get(slot)?.as_type().map(Fill::Type)
            }
            Hole::ReceiverTy { owner } => {
                let slot = self.layout.get_receiver_ty_slot(owner)?;
                self.args.get(slot)?.as_type().map(Fill::Type)
            }
            Hole::ArrayLengthParam { owner, index } => {
                let slot = self.layout.param_slot(owner, index)?;
                match self.args.get(slot)? {
                    GenericArg::Len(len) => Some(Fill::ArrayLength(*len)),
                    GenericArg::Type(_) => None,
                }
            }
            Hole::ArrayConstLength(_) => None,
        }
    }
}
