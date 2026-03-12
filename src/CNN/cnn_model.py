from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

def build_cnn(input_shape=(224,224,3)):
    base = ResNet50(weights=None,include_top=False,input_shape=input_shape)
    base.trainable = False  # transfer learning
    x = GlobalAveragePooling2D()(base.output)
    x = Dense(128, activation="relu")(x)
    output = Dense(1, activation="sigmoid")(x)
    model = Model(inputs=base.input, outputs=output)
    model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
    return model
