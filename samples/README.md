# samples

This folder used to hold 32 nearest-neighbor 192×192 training-face crops (eight per class: `happy`, `sad`, `neutral`, `surprise`) and `sheet.png`. Those portraits were removed from the current tree. They were identifiable people from the course dataset, including children, and they are not published with this repository.

When the course archive is unpacked locally, the images live at `data/Facial_emotion_images/{train,validation,test}/{happy,sad,neutral,surprise}`. That folder is gitignored. Do not commit those faces, the zip, or model weights.

Class-mean averages remain in `models/figures/mean_faces.png` and in the notebook. Those figures are pixel averages across a class, not a portrait of one person.
