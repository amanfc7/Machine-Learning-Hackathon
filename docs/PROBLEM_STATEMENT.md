# 1.8. Segmentation Quality Assessment Without Ground Truth (Michele Darrow, Mark Basham, Angus Kirkland, Rosalind Franklin Institute)

**Challenge:** Automated segmentation of 3D microscopy datasets is becoming increasingly accessible, but evaluating its quality still often requires expert annotations. As datasets grow, manual verification becomes impractical. Develop an approach to assess segmentation quality and identify potential errors without relying on ground truth labels.

## Input:

- 2D and 3D microscopy datasets and their predicted segmentation labels, some with corresponding ground-truth annotations and some without.

## Expected output:

- Automated assessment of segmentation quality without ground truth.
- Ranking of all predictions provided for each tomogram.
- Quality metrics and/or spatial maps identifying potentially incorrect outcomes or regions.
- A strategy for prioritizing datasets or regions requiring expert review.

**Datasets:** 3 datasets have been provided for this work. Each has a different use-case and is therefore challenging in a different way.

1. Synaptic vesicle segmentations from cryoET data: <https://zenodo.org/records/24830753>
   1. 47 cryoET tomograms are provided with up to 8 segmentation predictions for each tomogram. 5 ground truth examples are also provided.
2. Tissue segmentations from synchrotron CT data of human placenta: <https://zenodo.org/records/24831145>
   1. 20 sCT tomograms are provided with up to 10 segmentation predictions for each tomogram. 2 ground truth examples are also provided.
3. In-process 2D cryogenic plasma focused ion beam SEM (FIB-SEM) automation images of lamella milling: <https://zenodo.org/records/24786597>
   1. 169 different 2D SEM images showing multiple components of interest with up to 4 segmentation predictions of varying quality. The key.csv document provides the correct answers. A second set of 169 2D images has been held back for testing developed solutions.

## Contacts:

Michele Darrow ([michele.darrow@rfi.ac.uk](mailto:michele.darrow@rfi.ac.uk))

Mark Basham ([mark.basham@rfi.ac.uk](https://mark.basham@rfi.ac.uk/))

Angus Kirkland ([angus.kirkland@materials.ox.ac.uk](mailto:angus.kirkland@materials.ox.ac.uk))