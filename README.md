# RO_011

## Predicting emotions

To test the code you can follow the steps:

### 1 - Getting the data

First you need to download the data from:

https://www.kaggle.com/datasets/msambare/fer2013

### 2 - Getting image from webcam

Now to get a real image of yourself, you can use:

'python webcam.py'

and then with the camera on you press "SPACE" to take the picture and "Q" if you want to quit

the last picture you take will be saved 

### 3 - Predicting emotions with different models

The picture you took will be analysed by the 3 models developed here:

LBP + KNN 
HOG + Linear SVM (OvR) using scikit-image HOG + scikit-learn LinearSVC. 
mini-Xception (CNN) on FER-2013 

to do this just run:

'python emotions.py'

it'll give you all the information about the confidence, latency and which emotion was predicted

## Reviewing the code

If you want to undersntanfd how this code works and see the confusion matrix of each model you can:

## Impporting data and models: LBP + KNN and HOG + SVM

To import the data; training and testing already in the first two models, use

'python test.py'

## Training and testing the CNN

To run the code to train and test the CNN model, use:

'python cnn.py'



