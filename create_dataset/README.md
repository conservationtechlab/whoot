## Creating Datasets
#### To use for training and validating machine learning models.

### From Labelstudio

After audio has been labeled on labelstudio, we need to extract the start/stop times and create clips and group them into 5 folds.

Requirements:

	- Labelstudio labels in .json format
	- metadata.csv output from expand_birdnet_detections.py (used to create the labelstudio segments originally
	- A class list of all the classes as they are in labelstudio, csv text file.

1) Download the labels from labelstudio. Navigate to your project, Export > JSON > Export.

*Note: You do not need to have finished labeling a project to export, it will ignore clips that have not been reviewed AS LONG AS you have a check box on your labeling set-up that must be checked if there are no samples of interest.

2) Create a class list containing the labels exactly how they are in labelstudio, if you leave out a class, those labels will be ignored from the labelstudio output.

3) Run from_labelstudio.py, passing the paths to the various required files and an output folder (that will be created for you) that will store the resulting human validated clips. 
