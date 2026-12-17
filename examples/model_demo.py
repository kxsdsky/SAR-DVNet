"""Exercise all three modules without a checkpoint or any image file."""
import torch

from models.egsa import EGSA
from models.lprm_align_up import LPRMAlignUp
from models.lqe import LQE, decode
from models.losses import quality_focal


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    p5 = EGSA()(torch.randn(1, 512, 20, 20))
    feature = LPRMAlignUp(source_channels=512)(p5, torch.randn(1, 128, 40, 40))
    edges = torch.randn(2, 4, 16, requires_grad=True)
    classes = torch.randn(2, 3, requires_grad=True)
    scores = LQE()(classes, edges)
    anchors = torch.tensor([[128., 208.], [224., 288.]])
    boxes, centers, covariance = decode(edges, anchors, 16)
    loss = quality_focal(scores, torch.tensor([0, -1]), torch.tensor([0.7, 0.]))
    (feature.square().mean() + loss.mean() + covariance.mean()).backward()
    print("Synthetic tensors only. P5 and fusion:", tuple(p5.shape), tuple(feature.shape))
    print("Boxes, centers and covariance:", boxes.shape, centers.shape, covariance.shape)
    print("Zero-initialized score residual:", (classes - scores).abs().max().item())


if __name__ == "__main__":
    main()
