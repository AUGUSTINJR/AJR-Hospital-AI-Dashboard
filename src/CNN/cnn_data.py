import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data(csv_path, img_dir):
    df = pd.read_csv(csv_path)
    df["label"] = df["Finding Labels"].apply(lambda x: "normal" if x == "No Finding" else "disease")
    df["label"] = df["label"].astype(str)
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    datagen = ImageDataGenerator(rescale=1./255)
    train_gen = datagen.flow_from_dataframe(
        train_df,
        directory=img_dir,
        x_col="Image Index",
        y_col="label",
        target_size=(224,224),
        class_mode="binary",
        batch_size=32)
    val_gen = datagen.flow_from_dataframe(
        val_df,
        directory=img_dir,
        x_col="Image Index",
        y_col="label",
        target_size=(224,224),
        class_mode="binary",
        batch_size=32)
    return train_gen, val_gen
