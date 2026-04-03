# %%
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd

from keras.utils import image_dataset_from_directory
from keras.models import Sequential
from keras import layers

from keras.callbacks import EarlyStopping

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# %% [markdown]
# ### Učitavanje podataka

# %%
main_path = './data/'
img_size = (84, 84)
batch_size = 64

# Train dataset
train_data = image_dataset_from_directory(
    main_path + 'train',
    image_size=img_size,
    batch_size=batch_size,
    shuffle=True,
    seed=42
)

# Validation dataset
val_data = image_dataset_from_directory(
    main_path + 'val',
    image_size=img_size,
    batch_size=batch_size,
    shuffle=False
)

# Test dataset
test_data = image_dataset_from_directory(
    main_path + 'test',
    image_size=img_size,
    batch_size=batch_size,
    shuffle=False
)

# Class info
classes = train_data.class_names
num_classes = len(classes)

print(f'Dataset ima sledece klase: {classes}')

# %% [markdown]
# ### Prikaz podataka

# %% spajanje i razdvnanje podataka

all_data = train_data.concatenate(val_data).concatenate(test_data)

images_list = []
labels_list = []

for x_batch, y_batch in all_data:
    images_list.append(x_batch.numpy())
    labels_list.append(y_batch.numpy())

images = np.vstack(images_list)
labels = np.hstack(labels_list)



# %% po jedna slika iz svake klase

num_classes = len(classes)

plt.figure()

for i, class_name in enumerate(classes):
    # get all indices belonging to class i
    class_indices = np.where(labels == i)[0]

    # randomly pick one index
    idx = np.random.choice(class_indices)

    # plot the image
    plt.subplot(1, num_classes, i + 1)
    plt.imshow(images[idx].astype('uint8'))
    plt.title(class_name)
    plt.axis('off')

plt.savefig("figures/primeri.pdf", bbox_inches="tight")
plt.show()

# %% histogram

plt.figure()
plt.hist(labels, bins=[-0.25, 0.25, 0.75, 1.25])

plt.xticks([0, 1], ['Awake', 'Sleepy'])

plt.title('Raspodela podataka po klasama')
plt.xlabel('Klase')
plt.ylabel('Broj podataka')

plt.savefig("figures/histogram.pdf", bbox_inches="tight")
plt.show()


# %% [markdown]
# ### Augmentacija podataka

# efektivno pomaze i protiv preobucavanja
# %%  # bice kao deo neuralne mreze
data_augmentation = Sequential([
    layers.Input(shape=(img_size[0], img_size[1], 3)),
    layers.RandomRotation(0.25),  # random rotira slike za ugao od 0 do 0.25 radijana, na levo ili desno
    layers.RandomFlip('horizontal'),
    layers.RandomZoom(0.1),  # random povecanje do 10%
])


# %% [markdown]
# ### Treniranje konvolucione mreže

# %%
def cnn_model(num_classes):
    model = Sequential([
        data_augmentation,
        layers.Conv2D(16, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),  # cesto se koristi posle konv sloja, poboljsava performanse, normalizuje podatke
        layers.MaxPooling2D(),

        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),  # cesto se koristi posle konv sloja, poboljsava performanse, normalizuje podatke
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),  # cesto se koristi posle konv sloja, poboljsava performanse, normalizuje podatke
        layers.MaxPooling2D(),

        layers.Dropout(0.5),  # protiv preobucavanja
        layers.Flatten(),  # da bi mogli da udjemo u FC sloj sad
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')  # izlazni sloj
    ])

    model.compile('adam',
                  loss='binary_crossentropy',
                  metrics=[
                      'accuracy'])  # sparse_categorical_crossentropy se koristi jer ovde nismo koristili enkodovanje labela

    return model


# %%
model = cnn_model(num_classes)
# %%
model.summary()  # idalje je najveci broj parametara u FC slojevima

# %%
es = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1)
history = model.fit(train_data,
                    epochs=50,
                    validation_data=val_data,
                    callbacks=[es])  # batch-evi su definisani ranije

# %%
plt.figure()
plt.subplot(121)
plt.plot(history.history['accuracy'],label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.xlabel('Epochs')
plt.title('Accuracy')
plt.legend()
plt.subplot(122)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Loss')
plt.xlabel('Epochs')
plt.legend()
plt.savefig("figures/krive_treniranja.pdf", bbox_inches="tight")
plt.show()


# %% CM za test skup
y_true_test = np.array([])
y_pred_test = np.array([])
for img, lab in test_data:
    y_true_test = np.concatenate((y_true_test, lab.numpy()))  # lab je tipa tensora, pa ih konvertujemo u np nizove
    y_pred_prob_test = model.predict(img, verbose=0)  # ovo daje niz verovatnoca za svaku od klasa
    y_pred_test = np.concatenate((y_pred_test, np.round(y_pred_prob_test).reshape(-1, )))

print(f"Tačnost modela je: {100 * accuracy_score(y_true_test, y_pred_test):.2f}%")

# %%
cm_test = confusion_matrix(y_true_test, y_pred_test)
ConfusionMatrixDisplay(confusion_matrix=cm_test, display_labels=classes).plot()
plt.savefig("figures/kofuziona_matrica_test.pdf", bbox_inches="tight")
plt.show()


# %% CM za train skup
y_true_train = np.array([])
y_pred_train = np.array([])
for img, lab in train_data:
    y_true_train = np.concatenate((y_true_train, lab.numpy()))  # lab je tipa tensora, pa ih konvertujemo u np nizove
    y_pred_prob_train = model.predict(img, verbose=0)  # ovo daje niz verovatnoca za svaku od klasa
    y_pred_train = np.concatenate((y_pred_train, np.round(y_pred_prob_train).reshape(-1, )))

print(f"Tačnost modela je: {100 * accuracy_score(y_true_train, y_pred_train):.2f}%")

# %%
cm_train = confusion_matrix(y_true_train, y_pred_train)
ConfusionMatrixDisplay(confusion_matrix=cm_train, display_labels=classes).plot()
plt.savefig("figures/konfuziona_matrica_train.pdf", bbox_inches="tight")
plt.show()

# %% Metrike

TN, FP, FN, TP = cm_test.ravel()  # izvuce parametre iz polja konfuzione matrice

# Accuracy
ACC = (TN + TP) / np.sum(cm_test)
print(f"Tacnost: {ACC:.4f}")

# Precision
P = TP / (TP + FP) if (TP + FP) != 0 else 0  # da ne bi delili sa nula
print(f"Preciznost: {P:.4f}")

# Recall / Sensitivity
R = TP / (TP + FN) if (TP + FN) != 0 else 0
print(f"Osetljivost: {R:.4f}")

# Specificity
S = TN / (TN + FP) if (TN + FP) != 0 else 0
print(f"Specificnost: {S:.4f}")

# F1-score
F1 = 2 * P * R / (P + R) if (P + R) != 0 else 0
print(f"F1-skor: {F1:.4f}")

# Balanced accuracy
BA = (S + R) / 2
print(f"Balansirana tacnost: {BA:.4f}")

# %%

images_list_test = []
labels_list_test = []

for img_batch, lab_batch in test_data:
    images_list_test.append(img_batch.numpy())
    labels_list_test.append(lab_batch.numpy())

images_test = np.vstack(images_list_test)
labels_test = np.hstack(labels_list_test)

# %%
tacna_predikcija = y_true_test==y_pred_test

idx_tacno = np.where(tacna_predikcija == 1)[0]
idx_netacno = np.where(tacna_predikcija == 0)[0]
print(len(idx_tacno))
print(len(idx_netacno))

idx_dobro = np.random.choice(idx_tacno, size=min(5,len(idx_tacno)), replace=False)
idx_lose  = np.random.choice(idx_netacno, size=min(5,len(idx_netacno)), replace=False)

# %% prikaz primera dobro i lose klasifikovanih

plt.figure()
for i in range(len(idx_dobro)):
    plt.subplot(2, 5, i+1)
    plt.imshow(images_test[idx_dobro[i]].astype('uint8'))
    plt.title("Klasa: \n" + classes[labels_test[idx_dobro[i]]])
    plt.axis('off')
for i in range(len(idx_lose)):
    plt.subplot(2, 5, i+len(idx_dobro)+1)
    plt.imshow(images_test[idx_lose[i]].astype('uint8'))
    plt.title("Klasa: \n" + classes[labels_test[idx_lose[i]]])
    plt.axis('off')
plt.savefig("figures/primeri_klasifikacije.pdf", bbox_inches="tight")
plt.show()




