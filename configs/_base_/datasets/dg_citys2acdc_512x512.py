_base_ = [
    "./fog-acdc_512x512.py",
    "./night-acdc_512x512.py",
    "./rain-acdc_512x512.py",
    "./snow-acdc_512x512.py",
    "./cityscapes_512x512.py",
    "./bdd100k_512x512.py",
    "./mapillary_512x512.py",
]

gta_dg_val_pipeline = [
    dict(type="LoadImageFromFile", imdecode_backend="pillow"),
    dict(type="Resize", scale=(1280, 720), keep_ratio=True),
    dict(type="LoadAnnotations", imdecode_backend="pillow"),
    dict(type="PackSegInputs"),
]

val_gta_1000 = dict(
    type="CityscapesDataset",
    data_root="./data/gta/",
    data_prefix=dict(
        img_path="images",
        seg_map_path="labels",
    ),
    img_suffix=".png",
    seg_map_suffix="_labelTrainIds.png",
    indices=1000,
    pipeline=gta_dg_val_pipeline,
)

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type="InfiniteSampler", shuffle=True),
    dataset={{_base_.train_cityscapes}},
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="ConcatDataset",
        datasets=[
            {{_base_.val_night_acdc}},
            {{_base_.val_snow_acdc}},
            {{_base_.val_fog_acdc}},
            {{_base_.val_rain_acdc}},
            {{_base_.val_bdd}},
            {{_base_.val_mapillary}},
            val_gta_1000,
        ],
    ),
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type="DGIoUMetric",
    iou_metrics=["mIoU"],
    dataset_keys=["night/", "snow/", "fog/", "rain/", "bdd", "map", "gta"],
    mean_used_keys=["night/", "snow/", "fog/", "rain/", "bdd", "map", "gta"],
)
test_evaluator = val_evaluator

tta_pipeline = [
    dict(type="LoadImageFromFile", imdecode_backend="pillow"),
    dict(
        type="TestTimeAug",
        transforms=[
            [
                dict(type="Resize", scale=(1024, 512), keep_ratio=True),
                dict(type="Resize", scale=(1536, 768), keep_ratio=True),
            ],
            [
                dict(type="RandomFlip", prob=0.0),
                dict(type="RandomFlip", prob=1.0),
            ],
            [dict(type="LoadAnnotations", imdecode_backend="pillow")],
            [dict(type="PackSegInputs")],
        ],
    ),
]
