from pathlib import Path

from he_preprocessing.normalization.references import load_slide_reference

Path("slides.csv").write_text(
    "slide,mean_0,mean_1,mean_2,std_0,std_1,std_2\n"
    "001,70,15,-10,8,5,4\n"
    "002,65,20,-12,9,6,5\n"
)
# To use it: normalizer.transform(tile, **reference)
reference = load_slide_reference("slides.csv", "reinhard", slide="002")
print(reference["slide_means"].tolist())  # [65.0, 20.0, -12.0]
print(reference["slide_stds"].tolist())  # [9.0, 6.0, 5.0]
