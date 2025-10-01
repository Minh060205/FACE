import os
import numpy as np
import cv2
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from sklearn.model_selection import train_test_split

# ================== Cấu hình ==================
dataset_path = "dataset_face"  
people = ["chipu", "sontungmtp", "hieuthuhai"]
img_size = (64, 64)

# ================== Tiền xử lý dữ liệu ==================
X = []
y = []

for idx, person in enumerate(people):
    person_folder = os.path.join(dataset_path, person)
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue  
        img = cv2.resize(img, img_size)
        img = img.flatten().astype('float32') / 255.0
        X.append(img)
        y.append(idx)

X = np.array(X)
y = np.array(y)
y = to_categorical(y, num_classes=len(people))

# ================== Chia train/test ==================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================== Xây ANN model ==================
model = Sequential()
model.add(Input(shape=(img_size[0] * img_size[1],)))
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(people), activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ================== Huấn luyện ==================
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16
)

# ================== Lưu model ==================
model.save("models/face_ann_model.h5")
print("✅ Model đã được lưu thành công: face_ann_model.h5")
