# Model and media provenance

## Model

The installer downloads the [Xenova ONNX conversion](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) of [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). The conversion repository declares MIT. See also the [upstream CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE). We use the quantized vision and text graphs plus tokenizer. No training, conversion or weight distribution occurs in this repository. [The installer](../shotweave/model.py) pins a revision and all three SHA-256 checksums.

## Footage

Each linked Wikimedia Commons file page identifies its footage as [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The links provide original uploader information and source history. The [manifest](../bench/sources.json) pins download URLs, source checksums and our English queries. On checksum mismatch, stop and review the source revision before updating any hash.

| Key | Commons file page |
|---|---|
| elephant | [Elephant.webm](https://commons.wikimedia.org/wiki/File:Elephant.webm) |
| train | [Tokyo - Kawagoe train passing by platform.webm](https://commons.wikimedia.org/wiki/File:Tokyo_-_Kawagoe_train_passing_by_platform.webm) |
| fire | [ABOedit2015-Video-Fire.webm](https://commons.wikimedia.org/wiki/File:ABOedit2015-Video-Fire.webm) |
| egret | [Great egret (Ardea alba).webm](https://commons.wikimedia.org/wiki/File:Great_egret_%28Ardea_alba%29.webm) |
| jelly | [VIDEO Warty comb jelly Aquarium of the Pacific (July 2023).webm](https://commons.wikimedia.org/wiki/File:VIDEO_Warty_comb_jelly_Aquarium_of_the_Pacific_%28July_2023%29.webm) |
| cat | [Stray cat from Istambul.webm](https://commons.wikimedia.org/wiki/File:Stray_cat_from_Istambul.webm) |
| waterfall | [Mma Legage Waterfall video.webm](https://commons.wikimedia.org/wiki/File:Mma_Legage_Waterfall_video.webm) |
| butterfly | [Monarch butterfly 1.webm](https://commons.wikimedia.org/wiki/File:Monarch_butterfly_1.webm) |
| traffic | [Traffic on Meiji-dori in Jingumae, Shibuya, Tokyo.webm](https://commons.wikimedia.org/wiki/File:Traffic_on_Meiji-dori_in_Jingumae%2C_Shibuya%2C_Tokyo.webm) |
| turtle | [Turtle swimming Lake Eola (Orlando) May 2023.webm](https://commons.wikimedia.org/wiki/File:Turtle_swimming_Lake_Eola_%28Orlando%29_May_2023.webm) |

The repository contains four media files.

- [street.mp4](street.mp4) uses five seconds of the traffic clip above, converted to silent 960 × 720 H.264 at 20 fps. Rebuild with `uv run python -m bench.street`.
- [tracking.gif](tracking.gif) shows actual local playback, filters and visual search using the CC0 street sample and reels.
- [sample.mp4](sample.mp4) is a silent 15-second montage of the butterfly, fire, egret, turtle and jelly clips, three seconds each. Rebuild with `uv run python -m bench.sample` after populating the benchmark cache.
- [demo.gif](demo.gif) is a local browser recording of the application searching the three benchmark reels. All visible previews and playback frames come from the sources above. The recording is resized and palette-encoded for GitHub.

The code license applies to the original software. The footage retains its CC0 dedication. Upstream models, packages and codecs have their own terms. The runtime downloads weights separately. The project distributes no container image or dependency binaries.

## Detection and association

The [YOLOX ONNX model table](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/README.md) links to the official YOLOX-Tiny 416 × 416 COCO release. [The detector module](../shotweave/detector.py) fetches its unmodified ONNX file from release 0.1.1rc0 and verifies SHA-256. The source project publishes an [Apache 2.0 license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE). This repository makes no separate grant for pretrained weights. See the [upstream discussion of redistribution](https://github.com/Megvii-BaseDetection/YOLOX/issues/1865) before bundling weights or planning commercial use.

The [trackers package](https://pypi.org/project/trackers/2.7.1/) provides the Apache 2.0 implementation of [ByteTrack](https://arxiv.org/abs/2110.06864) by Zhang et al. The package is installed from the lockfile. No model weights or tracker source code are vendored.

## KITTI research benchmark

Credit to Andreas Geiger, Philip Lenz and Raquel Urtasun, *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012. The [tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) and [sensor description](https://www.cvlibs.net/datasets/kitti/setup.php) document the original data and 10 Hz acquisition. The [dataset terms](https://www.cvlibs.net/datasets/kitti/index.php) specify [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Use the optional KITTI experiment for noncommercial research under those terms. The downloader uses the official KITTI storage endpoint. Only aggregate measurements are included here. No KITTI images, labels, tracks, embeddings or recordings are distributed.

The mobility experiment also fetches KITTI tracking calibration and OXTS packets under the same terms. [The evaluation code](../bench/world.py) pins the two archive digests. The pose conversion follows the coordinate conventions in the [KITTI raw data documentation](https://www.cvlibs.net/datasets/kitti/raw_data.php). Location data stays in the local research cache.

## Appearance models

The [local installer](../shotweave/reid.py) verifies three Open Model Zoo artifacts before use. These downloads are separate from the code license. Review the upstream model terms for your intended use.

- [vehicle-reid-0001](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/vehicle-reid-0001/README.md) uses an OSNet-AIN vehicle encoder. The [model manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/vehicle-reid-0001/model.yml) links to the original license and ONNX artifact. The application passes RGB 208 × 208 inputs and uses 512-dimensional output.
- [person-reidentification-retail-0288](https://docs.openvino.ai/2023.3/omz_models_model_person_reidentification_retail_0288.html) uses a full-body crop. The [manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-reidentification-retail-0288/model.yml) describes the OpenVINO files. The application passes BGR 128 × 256 inputs and uses 256-dimensional output.

The app stores appearance descriptors locally. Process only footage you have permission to analyze. Treat the library and its backups as sensitive. The software makes no identity claim.
