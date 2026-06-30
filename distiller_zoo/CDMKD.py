from __future__ import print_function

import torch.nn as nn
import torch.nn.functional as F
import torch


def cosine_similarity(a, b, eps=1e-8):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + eps)


def pearson_correlation(a, b, eps=1e-8):
    return cosine_similarity(a - a.mean(1).unsqueeze(1),
                             b - b.mean(1).unsqueeze(1), eps)
def topk_mask_logits(logits: torch.Tensor, k: int) -> torch.Tensor:

    topk_idx = torch.topk(logits, k, dim=1).indices
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(1, topk_idx, True)
    return logits * mask

def _get_gt_mask(logits, target):
    target = target.reshape(-1)
    mask = torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1).bool()
    return mask


def _get_other_mask(logits, target):
    target = target.reshape(-1)
    mask = torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0).bool()
    return mask


def cat_mask(t, mask1, mask2):
    t1 = (t * mask1).sum(dim=1, keepdims=True)
    t2 = (t * mask2).sum(1, keepdims=True)
    rt = torch.cat([t1, t2], dim=1)
    return rt


class CADA(nn.Module):
    def __init__(self, T=4.0, alpha=1.0, beta=4.0):
        super(CADA, self).__init__()
        self.T = T
        self.alpha = alpha
        self.beta = beta
    def forward(self, logit_s, logit_t_list, target, opt=None):

        T = self.T
        alpha = self.alpha
        beta = self.beta
        gt_mask = _get_gt_mask(logit_s, target)
        other_mask = _get_other_mask(logit_s, target)

        pred_s = F.softmax(logit_s / T, dim=1)
        pred_t_list = [F.softmax(logit_t / T, dim=1) for logit_t in logit_t_list]
        pred_t_mean = torch.stack(pred_t_list, dim=0).mean(dim=0)  # (N, C)
        pred_s_tckd = cat_mask(pred_s, gt_mask, other_mask)
        pred_t_tckd = cat_mask(pred_t_mean, gt_mask, other_mask)
        log_pred_s_tckd = torch.log(pred_s_tckd)
        tckd_loss = (
            F.kl_div(log_pred_s_tckd, pred_t_tckd, reduction="batchmean") * (T**2)
        )
        nckd_loss_all = []
        logit_s_ngt = logit_s
        for logit_t in logit_t_list:
            logit_t_ngt = logit_t
            pred_t_ngt = F.softmax(logit_t_ngt / T - 1e9 * gt_mask, dim=1)
            log_pred_s_ngt = F.log_softmax(logit_s_ngt / T - 1e9 * gt_mask, dim=1)
            nckd_loss_i = (
                    F.kl_div(log_pred_s_ngt, pred_t_ngt, reduction="batchmean") * (T ** 2)
            )
            nckd_loss_all.append(nckd_loss_i)
        nckd_loss = torch.stack(nckd_loss_all).mean()
        loss = alpha * tckd_loss + beta * nckd_loss
        return loss


class FDR(nn.Module):
    def __init__(self):
        super(FDR, self).__init__()
        self.crit_ce = nn.CrossEntropyLoss(reduction='none')
        self.crit_mse = nn.MSELoss(reduction='mean')

    def forward(self, f_s_list, f_t_list, logit_t_list, target, opt):

        # logit
        loss_t_list = [self.crit_ce(logit_t, target) for logit_t in logit_t_list]
        loss_t = torch.stack(loss_t_list, dim=0)
        min_idx = loss_t.argmin(0)
        best_logit = torch.stack(logit_t_list, dim=0)[min_idx, torch.arange(opt.batch_size, device=min_idx.device), :]
        best_topk_logits = topk_mask_logits(best_logit, opt.k)
        teacher_topk_logits = [topk_mask_logits(logit_t, opt.k) for logit_t in logit_t_list]

        topk_pearson = torch.stack([
            pearson_correlation(best_topk_logits, logit_t)
            for logit_t in teacher_topk_logits
        ], dim=1)  # [B, N]
        score = F.softmax(topk_pearson / opt.tau, dim=1).detach()
        loss_dir_list = []

        for i, (f_t, f_s) in enumerate(zip(f_t_list, f_s_list)):
            f_s = f_s.view(f_s.size(0), -1)
            f_t = f_t.view(f_t.size(0), -1)
            f_s = f_s - f_s.mean(1, keepdim=True)
            f_t = f_t - f_t.mean(1, keepdim=True)

            loss_dir = 1 - F.cosine_similarity(F.normalize(f_s, dim=1),
                                               F.normalize(f_t, dim=1), dim=1)
            loss_dir_list.append(loss_dir)

        dir = torch.mul(torch.stack(loss_dir_list, dim=1), score).mean()
        loss_kd = dir

        return loss_kd, score

