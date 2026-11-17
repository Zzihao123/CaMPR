from torch import nn
def encoder(in_ch, dim):

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(inplace=True), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(inplace=True))
    return nn.Sequential(block(in_ch, 24), block(24, 48), block(48, 72), block(72, dim), nn.AdaptiveAvgPool2d(1))
