# SSCD model

The project uses the official ResNet-50 DISC mixup TorchScript checkpoint from
the [SSCD repository](https://github.com/facebookresearch/sscd-copy-detection).
The upstream repository carries an
[MIT license](https://github.com/facebookresearch/sscd-copy-detection/blob/main/LICENSE).
Keep the downloaded checkpoint in the ignored models directory.

```powershell
curl.exe -L -o models/sscd_disc_mixup.torchscript.pt https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt
Get-FileHash models/sscd_disc_mixup.torchscript.pt -Algorithm SHA256
```

Verified checkpoint SHA-256:
`9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`.

The extractor applies EXIF orientation, RGB conversion, square 320-by-320
resizing, ImageNet mean/standard-deviation normalization and TorchScript
inference. It checks that each descriptor has 512 finite elements and
normalizes it to unit L2 length. Model weights stay frozen.
