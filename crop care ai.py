#cnn code
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# dataset path
dataset_path = "dataset"

# image preprocessing
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# CNN Model
model = models.Sequential()

model.add(layers.Conv2D(32,(3,3),activation='relu',input_shape=(224,224,3)))
model.add(layers.MaxPooling2D(2,2))

model.add(layers.Conv2D(64,(3,3),activation='relu'))
model.add(layers.MaxPooling2D(2,2))

model.add(layers.Conv2D(128,(3,3),activation='relu'))
model.add(layers.MaxPooling2D(2,2))

model.add(layers.Flatten())

model.add(layers.Dense(128,activation='relu'))
model.add(layers.Dense(train_data.num_classes,activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# training
model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# save model
model.save("model.h5")







#flask backend code
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

model = tf.keras.models.load_model("model.h5")

classes = ['Potato', 'Tomato', 'Corn', 'Pepper']

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def predict(img_path):

    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    img_array = img_array/255.0

    prediction = model.predict(img_array)

    predicted_class = classes[np.argmax(prediction)]

    return predicted_class


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_image():

    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)

    file.save(filepath)

    result = predict(filepath)

    return render_template('index.html', prediction=result, img_path=filepath)


if __name__ == "__main__":
    app.run(debug=True)




#frontend
<!DOCTYPE html>
<html>

<head>
    <title>Crop Disease Detection</title>
</head>

<body>

<h1>Crop Disease Detection using CNN</h1>

<form action="/predict" method="post" enctype="multipart/form-data">

    <input type="file" name="file" required>
    <br><br>

    <button type="submit">Predict Disease</button>

</form>

{% if prediction %}

<h2>Prediction : {{prediction}}</h2>

<img src="{{img_path}}" width="300">

{% endif %}

</body>

</html>