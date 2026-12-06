# Interview Preparation: Handwritten Digit Recognition

> Replace every number below with YOUR results from `assets/`. Practise saying answers in your own words.

## Project basics
**1. Explain your project in one minute.**
I trained a CNN on the MNIST dataset to recognise handwritten digits. I compared it with Logistic Regression, Random Forest and SVM, tested its robustness to rotation, shift and noise, analysed its mistakes, and deployed it as a Streamlit app where users can draw single or multiple digits or upload a photo.

**2. Which dataset did you use?**
MNIST: 70,000 grayscale 28x28 images, 60,000 for training and 10,000 for testing, classes roughly balanced.

**3. How is your project different from the usual MNIST project?**
Most stop at one accuracy score on the test set. I added baseline comparison, error analysis, robustness testing, MNIST-style preprocessing so real drawings work, multi-digit support, and confidence-based rejection of unclear input.

**4. Who has done this before? What is the best known result?**
LeNet-5 (1998) got about 99.05%. Ensembles with augmentation reach about 99.7%+. My goal was a lightweight single model near 99% that actually works on real input.

## Model and theory
**5. Why a CNN and not a normal neural network or SVM?**
Images have spatial structure. Convolutions share weights and detect local patterns like edges and curves, so a CNN needs fewer parameters and generalises better. My comparison showed (cite your numbers): CNN > SVM > Random Forest > Logistic Regression.

**6. Explain your architecture.**
Conv layers extract features, ReLU adds non-linearity, max-pooling reduces size and gives small shift tolerance, batch norm stabilises training, dropout reduces overfitting, dense layers combine features, softmax outputs probabilities for 10 classes.

**7. What is softmax? What loss did you use?**
Softmax converts raw scores into probabilities that sum to 1. Loss is sparse categorical cross-entropy, which penalises low probability on the true class. "Sparse" means labels are integers, not one-hot.

**8. Why divide pixels by 255?**
To scale inputs to 0-1, which makes training faster and more stable.

**9. How did you handle overfitting?**
Dropout, batch normalization, data augmentation, validation split and early stopping (restore best weights). I checked training vs validation curves.

**10. What are epoch, batch size, learning rate?**
Epoch = one pass over the training data. Batch size = images per weight update (128). Learning rate = step size of the optimiser (Adam default 0.001).

**11. Why a validation set as well as a test set?**
Validation is for tuning and early stopping. The test set is used only once at the end for an unbiased estimate.

## Evaluation
**12. Is accuracy enough?**
For balanced MNIST it is a good start, but I also looked at per-class precision/recall/F1 and the confusion matrix to see which digits fail.

**13. Which digits are confused and why?**
Typically 4↔9, 3↔5, 7↔1, 2↔7 because their shapes look similar when written carelessly (see `assets/misclassified.png`).

**14. What did the robustness test show?**
(Use your numbers.) Accuracy stays high for small rotations and shifts because of augmentation, and falls with large rotation or heavy noise. That tells us where the model is fragile.

## Real-world and deployment
**15. Drawn digits look different from MNIST. How did you handle that?**
MNIST digits are cropped, scaled to 20x20 and centered by center of mass in a 28x28 frame. My app does the same preprocessing, which greatly improved accuracy on user drawings.

**16. How does multi-digit recognition work?**
Threshold the image (Otsu), dilate to join broken strokes, find contours, sort boxes left to right, preprocess each box and classify separately.

**17. What if someone draws a letter or scribble?**
The model only knows 10 classes, so it will still output a digit. I flag low-confidence predictions with `?`. Softmax can still be overconfident, so a better fix is an extra "not a digit" class or EMNIST training.

**18. How did you deploy it?**
Streamlit app on Streamlit Community Cloud connected to my GitHub repo. The model is loaded once using `st.cache_resource`.

## Limitations and improvements
**19. What are the limitations?**
Digits only; digits must not touch in multi-digit mode; shadows or thin strokes in photos can break thresholding; MNIST has limited writing-style diversity.

**20. How would you improve it?**
Adaptive thresholding, train on EMNIST or add a reject class, use CRNN with CTC loss for connected handwriting, convert to TensorFlow Lite, add more augmentation or an ensemble.

## Personal questions
**21. What was the hardest part?**
Suggested honest answer: getting predictions right on my own drawings. The model scored well on MNIST but failed until I matched the preprocessing (crop, scale, center). That taught me that train and real-world data must look alike.

**22. What did you learn?**
End-to-end ML workflow: data, baseline, model, evaluation, error analysis, deployment, and honest reporting of limitations.
