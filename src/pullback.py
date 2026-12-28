"""The derived causal subspaces of resid_final and resid_post, the projection onto them, and the KL divergence between
two outputs.

Paper section: Sections 2.2 and 2.3 with Equations (2) and (3), and Appendix B with Lemmas 3 and 4.

Claim: In the paper's words, "the causal subspace of resid_final is span{u_i − ū}", and at resid_post "we treat the
length of the orthogonal component as a separate causal quantity and designate span{g_i} as the causal subspace of
resid_post", where g_i = γ ⊙ (u_i − ū) is the centered unembedding column i, rescaled entry-wise by γ.

Experiment: This module runs no experiment. The experiment scripts take their subspaces and their KL divergence here.

Saved Outputs: None. This module writes no files.

How the code works: resid_final_basis returns, for every model, an orthonormal basis of the span of the centered
unembedding columns, and window_basis returns an orthonormal basis of the span of the g_i. With full=True the columns
of all d_vocab vocabulary entries are used, which include the column of the BOS token, and the subspace has d_vocab −
1 dimensions. With full=False only the columns of the observable symbols are used, and the subspace has one dimension
fewer than their number. project returns the component of an activation inside a subspace.

kl_per_position returns the KL divergence from the output p of the first set of logits to the output q of the second,
over the vocabulary entries of the logits it is given. The experiments give it the logits of the observable symbols,
which leaves out the BOS token and renormalizes both outputs. The function computes KL(p || q) in double precision as
the sum of p (exp(d) − 1 − d) with d = log q − log p, which equals the sum of p (log p − log q) because p and q both
sum to one. kl returns the average of kl_per_position over contexts and token positions, per model.
"""
import torch


# The causal subspace of resid_post: the span of the g_i of Equation (3).
def window_basis(params, V=None, full=True):
    WU = params["unembed.W_U"]
    gam = params["ln_final.w"]
    U = WU if full else WU[:, :, :V]
    Uc = U - U.mean(-1, keepdim=True)
    G = gam[:, :, None] * Uc
    Q, _ = torch.linalg.qr(G[:, :, :-1].cpu())
    return Q.to(WU.device)


# The causal subspace of resid_final: the span of the centered unembedding columns of Equation (2).
def resid_final_basis(params, V=None, full=True):
    WU = params["unembed.W_U"]
    U = WU if full else WU[:, :, :V]
    Uc = U - U.mean(-1, keepdim=True)
    Q, _ = torch.linalg.qr(Uc[:, :, :-1].cpu())
    return Q.to(WU.device)


def project(x, Q):
    c = torch.einsum("mbpd,mdk->mbpk", x, Q)
    return torch.einsum("mbpk,mdk->mbpd", c, Q)


# KL(p || q) between the outputs of two sets of logits, at every token position.
def kl_per_position(logits_p, logits_q):
    lp = logits_p.double().log_softmax(-1)
    lq = logits_q.double().log_softmax(-1)
    p, d = lp.exp(), lq - lp
    out = torch.where(d.abs() < 1, p * (torch.expm1(d) - d), lq.exp() - p - p * d).sum(-1)
    if not bool((out >= 0).all()):
        raise ValueError("a KL divergence is negative or not a number")
    return out


# The average KL divergence of every model over contexts and token positions.
def kl(logits_p, logits_q):
    return kl_per_position(logits_p, logits_q).mean((-1, -2))
