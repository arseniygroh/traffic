# Neural Networks with TensorFlow

## Model Architecture
I created a multi-layer Convolutional Neural Network using `models.Sequential()`, which builds the model as a stack of sequential layers. 

For the first layer, I applied 32 filters of size (3x3) to extract initial image features. This is followed by a `MaxPooling2D` layer to shrink the image matrix dimensions while keeping the most important visual information. I then repeated this Convolution and Pooling sequence to extract more complex features. 

A key property of this architecture is the use of `Dropout` layers, which prevent the model from overfitting and allow it to be more general and flexible. Also, it has `Flatten` layer that converts 2D feature maps into a 1D vector and `Dense` hidden layer with 128 connected neurons using ReLU activation function.

## Training vs. Testing Performance
During training, the `Dropout(0.25)` and `Dropout(0.5)` layers actively sabotaging the network by randomly turning off 25% to 50% of the neurons on every pass. It resulted in a lower accuracy of around 89% by the end of the final epoch.

However, during testing when all neurons are active the accuracy jumped up to **96.87%** and the final loss dropped to **0.1168**.

## Testing Custom Images
To test the trained network on a custom traffic sign, you can pass any tightly-cropped `.jpg` or `.png` image of a traffic sign to the prediction script:

```bash
python3 predict.py custom_sign.jpg
