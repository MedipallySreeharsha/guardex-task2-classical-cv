\# Guardex AI – Classical Computer Vision Object Detection



\## Overview

A lightweight fruit detection system built using classical computer vision techniques without YOLO or pre-trained object detection models.



\## Detection Method

\- HSV color-space conversion.

\- Hough Circle Transform for fruit candidate detection.

\- HSV color classification for apples and oranges.

\- Bounding circle and label visualization.



\## Technologies

\- Python

\- OpenCV

\- NumPy



\## Installation



```bash

pip install -r requirements.txt

```



\## Run



```bash

python main.py

```



\## Input

`images/input.png`



\## Output

`output/detected\_fruits.jpg`



\## Sample Result

\- Apples detected: 5

\- Oranges detected: 5

\- Total fruits detected: 10



The reported result is for the provided sample image. Performance on other images may require parameter adjustment.

