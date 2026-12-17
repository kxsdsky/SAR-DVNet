# Annotation conventions

Use tight boxes around visible extents and keep the Person, Craft and Vessel labels distinct. Person includes floating participants and manikins. Craft covers unpowered objects and Vessel covers powered boats. The study used two annotators and a same-class agreement threshold of 0.85 IoU.

Before scoring, exclude deck personnel, uncertain occlusions and regions below the 3 px discernibility limit using the reviewed masks. Keep independent trajectory keys through brief occlusions. Challenge labels can overlap. Preserve the original image scale and the letterbox transform when mapping centers or covariances. The public example uses abstract clip counts and carries no box annotations.
