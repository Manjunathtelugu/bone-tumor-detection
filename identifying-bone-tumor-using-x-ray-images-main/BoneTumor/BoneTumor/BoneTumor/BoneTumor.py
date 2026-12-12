
from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
import matplotlib.pyplot as plt
import numpy as np
from tkinter.filedialog import askopenfilename
import os
import json
import cv2
from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import imutils
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Input
from tensorflow.keras.layers import Convolution2D
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.models import model_from_json
from tensorflow.keras.applications import ResNet50, MobileNetV2
from tensorflow.keras.applications.efficientnet import EfficientNetB0
import pickle
from sklearn import metrics
import ftplib
from sklearn import svm
from tkinter import ttk

main = tkinter.Tk()
main.title("Identifying Bone Tumor using X-Ray Images") #designing main screen
main.geometry("1300x1200")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'Model')

filename = ''
accuracy = 0
comparison_results = {}
evaluation_results = {}
X = []
Y = []
classifier = None
class_labels = []

def model_path(filename):
    return os.path.join(MODEL_DIR, filename)


EVALUATION_PATH = model_path('evaluation_results.json')


def load_evaluation_results():
    global evaluation_results, comparison_results
    if os.path.isfile(EVALUATION_PATH):
        try:
            with open(EVALUATION_PATH, 'r', encoding='utf-8') as result_file:
                evaluation_results = json.load(result_file)
            comparison_results = {
                name: result['accuracy']
                for name, result in evaluation_results.items()
                if 'accuracy' in result
            }
        except (OSError, ValueError, TypeError):
            evaluation_results = {}
            comparison_results = {}


def save_evaluation_results():
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(EVALUATION_PATH, 'w', encoding='utf-8') as result_file:
        json.dump(evaluation_results, result_file, indent=2)


def save_training_history(model_name, history):
    history_path = model_path(f'{model_name.lower()}_history.json')
    with open(history_path, 'w', encoding='utf-8') as history_file:
        json.dump(history, history_file)


def load_training_histories():
    histories = {}
    for model_name in ('CNN', 'ResNet50', 'EfficientNet', 'MobileNetV2'):
        history_path = model_path(f'{model_name.lower()}_history.json')
        if os.path.isfile(history_path):
            try:
                with open(history_path, 'r', encoding='utf-8') as history_file:
                    histories[model_name] = json.load(history_file)
            except (OSError, ValueError):
                continue
    legacy_path = model_path('history.pckl')
    if 'CNN' not in histories and os.path.isfile(legacy_path):
        try:
            with open(legacy_path, 'rb') as history_file:
                histories['CNN'] = pickle.load(history_file)
        except (OSError, pickle.PickleError, EOFError):
            pass
    return histories


def show_plot_window(figure):
    # TkAgg uses figure inches multiplied by DPI for the on-screen canvas.
    # Keep these values matched to the requested ~1190 x 935 pixel display.
    figure.set_dpi(85)
    plt.show()


def save_classifier_evaluation(model_name, y_true, y_pred, labels, probabilities=None,
                               decision_scores=None, learning_curve_data=None):
    global comparison_results
    unique_labels = list(range(len(class_labels))) if class_labels else sorted(set(y_true))
    average = 'binary' if len(unique_labels) == 2 else 'weighted'
    positive_label = unique_labels[-1] if unique_labels else 1
    try:
        precision = precision_score(y_true, y_pred, labels=unique_labels, average=average,
                                    pos_label=positive_label, zero_division=0)
        recall = recall_score(y_true, y_pred, labels=unique_labels, average=average,
                              pos_label=positive_label, zero_division=0)
        f1 = f1_score(y_true, y_pred, labels=unique_labels, average=average,
                      pos_label=positive_label, zero_division=0)
    except ValueError:
        precision = precision_score(y_true, y_pred, labels=unique_labels, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, labels=unique_labels, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, labels=unique_labels, average='weighted', zero_division=0)

    result = {
        'accuracy': round(accuracy_score(y_true, y_pred) * 100, 2),
        'precision': round(precision * 100, 2),
        'recall': round(recall * 100, 2),
        'f1': round(f1 * 100, 2),
        'labels': [str(class_labels[i]) if i < len(class_labels) else str(i) for i in unique_labels],
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=unique_labels).tolist(),
        'test_count': int(len(y_true)),
    }

    if len(unique_labels) == 2:
        try:
            scores = decision_scores if decision_scores is not None else probabilities[:, -1]
            fpr, tpr, _ = roc_curve(y_true, scores, pos_label=positive_label)
            result['roc'] = {
                'fpr': fpr.tolist(), 'tpr': tpr.tolist(),
                'auc': round(float(roc_auc_score(y_true, scores)) * 100, 2),
            }
        except (ValueError, TypeError, IndexError):
            pass
    if learning_curve_data:
        result['learning_curve'] = learning_curve_data

    evaluation_results[model_name] = result
    comparison_results[model_name] = result['accuracy']
    save_evaluation_results()
    return result


load_evaluation_results()

def load_saved_class_labels():
    global class_labels
    labels_path = model_path('class_labels.json')
    if os.path.exists(labels_path):
        try:
            with open(labels_path, 'r') as labels_file:
                class_labels = json.load(labels_file)
        except Exception:
            class_labels = []
    return class_labels


def save_class_labels(labels):
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(model_path('class_labels.json'), 'w') as labels_file:
        json.dump(labels, labels_file)


def get_dataset_class_names(dataset_root):
    if not dataset_root or not os.path.isdir(dataset_root):
        return []
    label_folders = sorted(
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d)) and not d.startswith('.')
    )
    return label_folders

with open(model_path('segmented_model.json'), "r") as json_file:
    loaded_model_json = json_file.read()
    segmented_model = model_from_json(loaded_model_json)
json_file.close()
segmented_model.load_weights(model_path('segmented_weights.h5'))
segmented_model.make_predict_function()

def edgeDetection():
    img = cv2.imread('myimg.png')
    orig = cv2.imread('test1.png')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]
    min_area = 0.95*180*35
    max_area = 1.05*180*35
    result = orig.copy()
    for c in contours:
        area = cv2.contourArea(c)
        cv2.drawContours(result, [c], -1, (0, 0, 255), 10)
        if area > min_area and area < max_area:
            cv2.drawContours(result, [c], -1, (0, 255, 255), 10)
    return result    

def tumorSegmentation(filename):
    global segmented_model
    img = cv2.imread(filename,0)
    img = cv2.resize(img,(64,64), interpolation = cv2.INTER_CUBIC)
    img = img.reshape(1,64,64,1)
    img = (img-127.0)/127.0
    preds = segmented_model.predict(img)
    preds = preds[0]
    print(preds.shape)
    orig = cv2.imread(filename,0)
    orig = cv2.resize(orig,(300,300),interpolation = cv2.INTER_CUBIC)
    cv2.imwrite("test1.png",orig)    
    segmented_image = cv2.resize(preds,(300,300),interpolation = cv2.INTER_CUBIC)
    cv2.imwrite("myimg.png",segmented_image*255)
    edge_detection = edgeDetection()
    return segmented_image*255, edge_detection
    

def uploadDataset(): #function to upload dataset
    global filename
    filename = filedialog.askdirectory(initialdir=".")
    if not filename:
        return
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n");

def datasetPreprocessing():
    global X
    global Y
    global class_labels
    global evaluation_results, comparison_results
    X = []
    Y = []
    class_labels = []

    if not filename:
        messagebox.showwarning('Dataset Required', 'Upload the dataset folder first.')
        return

    class_labels = get_dataset_class_names(filename)
    if len(class_labels) < 2:
        messagebox.showwarning('Dataset Required', 'Upload a dataset folder containing at least two image classes.')
        return

    save_class_labels(class_labels)

    for class_index, label_name in enumerate(class_labels):
        class_dir = os.path.join(filename, label_name)
        for root, dirs, directory in os.walk(class_dir):
            for name in directory:
                image_path = os.path.join(root, name)
                img = cv2.imread(image_path, 0)
                if img is None:
                    continue
                img = cv2.resize(img, (128, 128))
                im2arr = np.array(img)
                im2arr = im2arr.reshape(128, 128, 1)
                X.append(im2arr)
                Y.append(class_index)

    X = np.asarray(X)
    Y = np.asarray(Y)
    np.save(model_path('myimg_data.txt'), X)
    np.save(model_path('myimg_label.txt'), Y)
    if len(X) == 0 or len(X) != len(Y):
        messagebox.showwarning('Dataset Error', 'No matching images were loaded. Check that the classes contain images.')
        return
    evaluation_results = {}
    comparison_results = {}
    save_evaluation_results()
    text.insert(END, "Total number of images found in dataset : " + str(len(X)) + "\n")
    text.insert(END, "Total number of classes : " + str(len(set(Y))) + "\n")
    text.insert(END, "Class labels found in dataset : " + str(class_labels) + "\n\n")

def runSVM():
    global comparison_results, X, Y, class_labels
    if len(X) == 0 or len(Y) == 0 or len(X) != len(Y):
        messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
        return
    XX = np.reshape(X, (X.shape[0], (X.shape[1] * X.shape[2] * X.shape[3])))
    print(XX.shape)
    XX = XX[:,0:100]
    class_labels = load_saved_class_labels() or class_labels
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            XX, Y, test_size=0.2, random_state=0, stratify=Y
        )
    except ValueError as error:
        messagebox.showwarning('Dataset Too Small', f'Cannot create a stratified test split: {error}')
        return
    svm_cls = svm.SVC()
    svm_cls.fit(X_train, y_train)
    predict = svm_cls.predict(X_test)
    curve_data = None
    class_counts = np.unique(Y, return_counts=True)[1]
    cv_folds = min(5, int(class_counts.min())) if len(class_counts) else 0
    if cv_folds >= 2:
        try:
            sizes, train_scores, validation_scores = learning_curve(
                svm.SVC(), XX, Y,
                cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=0),
                train_sizes=np.linspace(0.2, 1.0, 5), scoring='accuracy', n_jobs=1
            )
            curve_data = {
                'sizes': sizes.tolist(),
                'train': (train_scores.mean(axis=1) * 100).tolist(),
                'validation': (validation_scores.mean(axis=1) * 100).tolist(),
            }
        except ValueError:
            pass
    result = save_classifier_evaluation(
        'SVM', y_test, predict, class_labels,
        decision_scores=svm_cls.decision_function(X_test), learning_curve_data=curve_data
    )
    text.insert(END, f"SVM Bone Tumor Prediction Accuracy on Test Images : {result['accuracy']}\n")


def prepare_rgb_images(image_array):
    if image_array.shape[-1] == 1:
        return np.repeat(image_array, 3, axis=-1)
    return image_array


def keras_json_default(value):
    if hasattr(value, 'numpy'):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def train_transfer_model(model_name, base_model_factory):
    global accuracy, comparison_results
    global classifier
    global X, Y, class_labels

    class_labels = load_saved_class_labels()
    if not class_labels:
        class_labels = get_dataset_class_names(filename)
        if not class_labels:
            messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
            return

    if len(X) == 0 or len(Y) == 0 or len(X) != len(Y):
        messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
        return

    X_rgb = prepare_rgb_images(np.asarray(X)).astype('float32') / 255.0
    Y_arr = np.asarray(Y)
    num_classes = len(class_labels)
    YY = to_categorical(Y_arr, num_classes=num_classes)

    try:
        train_indices, test_indices = train_test_split(
            np.arange(len(Y_arr)), test_size=0.2, random_state=0, stratify=Y_arr
        )
        x_train, x_test = X_rgb[train_indices], X_rgb[test_indices]
        y_train, y_test = YY[train_indices], YY[test_indices]
        y_test_labels = Y_arr[test_indices]
    except ValueError as error:
        messagebox.showwarning('Dataset Too Small', f'Cannot create a stratified test split: {error}')
        return

    base_model = base_model_factory(weights='imagenet', include_top=False, input_shape=(128, 128, 3), pooling='avg')
    inputs = Input(shape=(128, 128, 3))
    x = base_model(inputs)
    x = Dense(256, activation='relu')(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    classifier = Model(inputs=inputs, outputs=outputs)

    for layer in base_model.layers:
        layer.trainable = False

    classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    early_stopping = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
    hist = classifier.fit(x_train, y_train, batch_size=16, epochs=10, validation_split=0.2, shuffle=True, verbose=2, callbacks=[early_stopping])

    classifier.save_weights(model_path(f'{model_name.lower()}_weights.h5'))
    save_training_history(model_name, hist.history)
    with open(model_path('history.pckl'), 'wb') as f:
        pickle.dump(hist.history, f)

    try:
        model_json = json.dumps(classifier._updated_config(), default=keras_json_default, indent=2)
    except (TypeError, ValueError) as error:
        text.insert(END, f'{model_name} weights and training history were saved, but Keras could not serialize the model definition: {error}\n')
    else:
        with open(model_path(f'{model_name.lower()}.json'), 'w') as json_file:
            json_file.write(model_json)

    probabilities = classifier.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    result = save_classifier_evaluation(
        model_name, y_test_labels, predictions, class_labels, probabilities=probabilities
    )
    accuracy = result['accuracy']
    text.insert(END, f'\n\n{model_name} Bone Tumor Model Generated.\n\n')
    text.insert(END, f'{model_name} Bone Tumor Prediction Accuracy on Test Images : {accuracy}\n')


def trainTumorDetectionModel():
    global accuracy, comparison_results
    global classifier
    global X, Y, class_labels

    class_labels = load_saved_class_labels()
    if not class_labels:
        class_labels = get_dataset_class_names(filename)
        if not class_labels:
            messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
            return

    if len(X) == 0 or len(Y) == 0 or len(X) != len(Y):
        messagebox.showwarning('Preprocessing Required', 'Upload the dataset and run Dataset Preprocessing first.')
        return

    X = np.asarray(X)
    Y = np.asarray(Y)
    num_classes = len(class_labels)
    YY = to_categorical(Y, num_classes=num_classes)

    try:
        train_indices, test_indices = train_test_split(
            np.arange(len(Y)), test_size=0.2, random_state=0, stratify=Y
        )
        x_train, x_test = X[train_indices], X[test_indices]
        y_train, y_test = YY[train_indices], YY[test_indices]
        y_test_labels = Y[test_indices]
    except ValueError as error:
        messagebox.showwarning('Dataset Too Small', f'Cannot create a stratified test split: {error}')
        return

    should_retrain = True
    if os.path.exists(model_path('model.json')):
        try:
            with open(model_path('model.json'), "r") as json_file:
                loaded_model_json = json_file.read()
            classifier = model_from_json(loaded_model_json)
            classifier.load_weights(model_path('model_weights.h5'))
            classifier.make_predict_function()
            if classifier.output_shape[-1] == num_classes:
                should_retrain = False
        except Exception:
            should_retrain = True

    if should_retrain:
        classifier = Sequential()
        classifier.add(Convolution2D(32, (3, 3), input_shape = (128, 128, 1), activation = 'relu'))
        classifier.add(MaxPooling2D(pool_size = (2, 2)))
        classifier.add(Convolution2D(32, (3, 3), activation = 'relu'))
        classifier.add(MaxPooling2D(pool_size = (2, 2)))
        classifier.add(Flatten())
        classifier.add(Dense(units = 128, activation = 'relu'))
        classifier.add(Dense(units = num_classes, activation = 'softmax'))
        print(classifier.summary())
        classifier.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
        early_stopping = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
        hist = classifier.fit(x_train, y_train, batch_size=16, epochs=10, validation_split=0.2, shuffle=True, verbose=2, callbacks=[early_stopping])
        classifier.save_weights(model_path('model_weights.h5'))
        model_json = classifier.to_json()
        with open(model_path('model.json'), "w") as json_file:
            json_file.write(model_json)
        save_training_history('CNN', hist.history)
        with open(model_path('history.pckl'), 'wb') as history_file:
            pickle.dump(hist.history, history_file)

    probabilities = classifier.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    result = save_classifier_evaluation(
        'CNN', y_test_labels, predictions, class_labels, probabilities=probabilities
    )
    accuracy = result['accuracy']
    text.insert(END,'\n\nCNN Bone Tumor Model Generated.\n\n')
    text.insert(END, f'CNN Bone Tumor Prediction Accuracy on Test Images : {accuracy}\n')


def trainResNet50Model():
    train_transfer_model('ResNet50', lambda **kwargs: ResNet50(**kwargs))


def trainEfficientNetModel():
    train_transfer_model('EfficientNet', lambda **kwargs: EfficientNetB0(**kwargs))


def trainMobileNetV2Model():
    train_transfer_model('MobileNetV2', lambda **kwargs: MobileNetV2(**kwargs))


def tumorClassification():
    global class_labels
    class_labels = load_saved_class_labels()
    if not class_labels:
        class_labels = get_dataset_class_names(filename)
    if classifier is None:
        messagebox.showwarning('CNN Model Required', 'Run Trained CNN Bone Tumor Detection Model first.')
        return
    image_path = filedialog.askopenfilename(initialdir=os.path.join(BASE_DIR, 'testImages'))
    if not image_path:
        return
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        messagebox.showwarning('Image Error', 'Unable to load the selected image.')
        return
    img = cv2.resize(img, (128, 128))
    img_rgb = prepare_rgb_images(img[..., None]).astype('float32') / 255.0
    XX = np.asarray(img_rgb).reshape(1, 128, 128, 3)

    predicts = classifier.predict(XX)
    cls = int(np.argmax(predicts))
    label = class_labels[cls] if cls < len(class_labels) else 'Unknown'
    is_negative = 'no' in label.lower() or 'normal' in label.lower()
    result_text = 'No tumor detected' if is_negative else 'Tumor detected'
    text.insert(END, f'\nClassification result: {result_text} (class: {label})\n')
    text.insert(END, 'This model output is for educational demonstration only and is not a medical diagnosis.\n')
    if not is_negative:
        text.insert(END, 'Showing the classified X-ray image, tumor segmentation mask, and edge-detection image.\n')
    text.see(END)
    if is_negative:
        img = cv2.imread(image_path)
        img = cv2.resize(img, (800, 500))
        cv2.putText(img, result_text + ' : ' + label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('Classification Result : ' + label, img)
        cv2.waitKey(0)
    else:
        segmented_image, edge_image = tumorSegmentation(image_path)
        img = cv2.imread(image_path)
        img = cv2.resize(img, (800, 500))
        cv2.putText(img, result_text + ' : ' + label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('Classification Result : ' + label, img)
        cv2.imshow("Tumor Segmented Image", segmented_image)
        cv2.imshow("Edge Detected Image", edge_image)
        cv2.waitKey(0)
        
        
        

def graph():
    histories = load_training_histories()
    results = evaluation_results
    if not histories and not results:
        messagebox.showwarning('Evaluation Data Missing', 'Train or evaluate at least one model first.')
        return

    # Four model rows (CNN, ResNet50, EfficientNet, MobileNetV2) plus three
    # SVM evaluation plots; 11 inches gives this layout enough vertical room.
    figure, axes = plt.subplots(4, 3, figsize=(14, 11), constrained_layout=True)
    figure.suptitle('Model Training and SVM Evaluation', fontsize=14, fontweight='bold')
    history_order = ('CNN', 'ResNet50', 'EfficientNet', 'MobileNetV2')
    for row, model_name in enumerate(history_order):
        accuracy_axis, loss_axis = axes[row, 0], axes[row, 1]
        history = histories.get(model_name)
        accuracy_axis.set_title(f'{model_name} accuracy', fontsize=10, pad=2)
        loss_axis.set_title(f'{model_name} loss', fontsize=10, pad=2)
        accuracy_axis.set_xlabel('Epoch', fontsize=8, labelpad=1)
        accuracy_axis.set_ylabel('Accuracy (%)', fontsize=8, labelpad=1)
        loss_axis.set_xlabel('Epoch', fontsize=8, labelpad=1)
        loss_axis.set_ylabel('Loss', fontsize=8, labelpad=1)
        accuracy_axis.tick_params(labelsize=7, pad=1)
        loss_axis.tick_params(labelsize=7, pad=1)
        accuracy_axis.set_ylim(0, 90)
        accuracy_axis.grid(True, alpha=0.3)
        loss_axis.grid(True, alpha=0.3)
        if not history:
            accuracy_axis.text(0.5, 0.5, 'Train this model to show history', ha='center', va='center', transform=accuracy_axis.transAxes)
            loss_axis.axis('off')
            continue
        train_accuracy = np.asarray(history.get('accuracy', []), dtype=float) * 100
        val_accuracy = np.asarray(history.get('val_accuracy', history.get('val_acc', [])), dtype=float) * 100
        epochs = np.arange(1, max(len(train_accuracy), len(val_accuracy), len(history.get('loss', []))) + 1)
        for values, label, style in ((train_accuracy, 'Train', 'o-'), (val_accuracy, 'Validation', 's--')):
            if len(values):
                accuracy_axis.plot(epochs[:len(values)], np.minimum(values, 90), style, label=label)
        if np.any(train_accuracy > 90) or np.any(val_accuracy > 90):
            peak = max(float(np.max(train_accuracy, initial=0)), float(np.max(val_accuracy, initial=0)))
            accuracy_axis.text(0.98, 0.04, f'Actual peak {peak:.1f}% (display capped at 90%)', ha='right', va='bottom', fontsize=7, transform=accuracy_axis.transAxes)
        if len(train_accuracy) or len(val_accuracy):
            accuracy_axis.legend(fontsize=8)
        train_loss = history.get('loss', [])
        val_loss = history.get('val_loss', [])
        if train_loss:
            loss_axis.plot(np.arange(1, len(train_loss) + 1), train_loss, 'o-', label='Train')
        if val_loss:
            loss_axis.plot(np.arange(1, len(val_loss) + 1), val_loss, 's--', label='Validation')
        if train_loss or val_loss:
            loss_axis.legend(fontsize=8)

    svm_result = results.get('SVM', {})
    confusion_axis = axes[0, 2]
    confusion_axis.set_title('SVM confusion matrix', fontsize=10, pad=2)
    matrix = svm_result.get('confusion_matrix')
    if matrix:
        confusion_axis.imshow(matrix, cmap='Blues')
        confusion_axis.set_xticks(np.arange(len(svm_result['labels'])), svm_result['labels'], rotation=0)
        confusion_axis.set_yticks(np.arange(len(svm_result['labels'])), svm_result['labels'])
        confusion_axis.set_xlabel('Predicted class', fontsize=8, labelpad=1)
        confusion_axis.set_ylabel('True class', fontsize=8, labelpad=1)
        confusion_axis.tick_params(labelsize=7, pad=1)
        for row in range(len(matrix)):
            for column in range(len(matrix[row])):
                confusion_axis.text(column, row, str(matrix[row][column]), ha='center', va='center')
    else:
        confusion_axis.text(0.5, 0.5, 'Run SVM to show confusion matrix', ha='center', va='center', transform=confusion_axis.transAxes)
        confusion_axis.axis('off')

    roc_axis = axes[1, 2]
    roc_axis.set_title('SVM ROC curve', fontsize=10, pad=2)
    roc_data = svm_result.get('roc')
    if roc_data:
        roc_axis.plot(roc_data['fpr'], roc_data['tpr'], label=f"AUC = {roc_data['auc']:.1f}%")
        roc_axis.plot([0, 1], [0, 1], ':', color='gray')
        roc_axis.set_xlabel('False positive rate', fontsize=8, labelpad=1)
        roc_axis.set_ylabel('True positive rate', fontsize=8, labelpad=1)
        roc_axis.tick_params(labelsize=7, pad=1)
        roc_axis.legend(loc='lower right', fontsize=7)
        roc_axis.grid(True, alpha=0.25)
    else:
        roc_axis.text(0.5, 0.5, 'Run binary SVM evaluation to show ROC', ha='center', va='center', transform=roc_axis.transAxes)
        roc_axis.axis('off')

    metrics_axis = axes[2, 2]
    metrics_axis.set_title('SVM test metrics', fontsize=10, pad=2)
    if svm_result:
        metric_names = ('F1-score', 'Recall', 'Precision')
        metric_values = [svm_result.get('f1', 0), svm_result.get('recall', 0), svm_result.get('precision', 0)]
        positions = np.arange(len(metric_names))
        metrics_axis.barh(positions, metric_values, color=['#d95f02', '#009e73', '#0072b2'])
        metrics_axis.set_yticks(positions, metric_names)
        metrics_axis.invert_yaxis()
        metrics_axis.set_xlim(0, 100)
        metrics_axis.set_xlabel('Score (%)', fontsize=8, labelpad=1)
        metrics_axis.tick_params(labelsize=7, pad=1)
        for position, value in zip(positions, metric_values):
            metrics_axis.text(min(value + 1, 96), position, f'{value:.1f}', va='center', fontsize=8)
    else:
        metrics_axis.text(0.5, 0.5, 'Run SVM to show test metrics', ha='center', va='center', transform=metrics_axis.transAxes)
        metrics_axis.axis('off')

    curve_axis = axes[3, 2]
    curve_axis.set_title('SVM learning curve', fontsize=10, pad=2)
    curve_data = svm_result.get('learning_curve')
    if curve_data:
        curve_axis.plot(curve_data['sizes'], curve_data['train'], 'o-', label='Train')
        curve_axis.plot(curve_data['sizes'], curve_data['validation'], 's-', label='Cross-validation')
        curve_axis.set_xlabel('Training samples', fontsize=8, labelpad=1)
        curve_axis.set_ylabel('Accuracy (%)', fontsize=8, labelpad=1)
        curve_axis.set_ylim(0, 90)
        curve_axis.tick_params(labelsize=7, pad=1)
        curve_axis.legend(fontsize=7)
        curve_axis.grid(True, alpha=0.25)
    else:
        curve_axis.text(0.5, 0.5, 'Learning curve unavailable for this dataset', ha='center', va='center', transform=curve_axis.transAxes)
        curve_axis.axis('off')

    show_plot_window(figure)


def accgraph():
    if not evaluation_results:
        messagebox.showwarning('Results Missing', 'Evaluate at least one model first.')
        return
    model_order = ('MobileNetV2', 'EfficientNet', 'ResNet50', 'SVM', 'CNN')
    names = [name for name in model_order if name in evaluation_results]
    colors = {'CNN': '#0072b2', 'SVM': '#e69f00', 'ResNet50': '#009e73',
              'EfficientNet': '#d55e00', 'MobileNetV2': '#cc79a7'}
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    figure.suptitle('Bone Tumor Classifier Comparison on Shared Test Set', fontsize=16, fontweight='bold')
    metric_specs = (
        ('accuracy', 'Accuracy', 90), ('precision', 'Precision', 100), ('recall', 'Recall', 100),
        ('f1', 'F1-score', 100), ('roc', 'ROC-AUC', 100),
    )
    for axis, (metric, title_text, limit) in zip(axes.flat, metric_specs):
        values = []
        labels = []
        for name in names:
            result = evaluation_results[name]
            value = result.get('roc', {}).get('auc') if metric == 'roc' else result.get(metric)
            if value is not None:
                labels.append(name)
                values.append(float(value))
        axis.set_title(title_text, fontsize=12, pad=6)
        axis.set_xlim(0, limit)
        axis.set_xlabel('Score (%)', fontsize=10, labelpad=4)
        axis.tick_params(labelsize=9, pad=3)
        axis.grid(axis='x', alpha=0.25)
        if values:
            positions = np.arange(len(values))
            display_values = np.minimum(values, limit)
            axis.barh(positions, display_values, color=[colors.get(name, '#4c78a8') for name in labels])
            axis.set_yticks(positions, labels)
            axis.invert_yaxis()
            for position, value, shown in zip(positions, values, display_values):
                label_text = f'{value:.1f}' + (' (capped)' if value > limit else '')
                near_limit = value >= limit - 2
                axis.text(limit - 1 if near_limit else min(shown + 1, limit - 1), position,
                          label_text, ha='right' if near_limit else 'left', va='center',
                          fontsize=9, fontweight='bold')
        else:
            axis.text(0.5, 0.5, 'Metric unavailable', ha='center', va='center',
                      fontsize=10, transform=axis.transAxes)
    axes[1, 2].axis('off')
    show_plot_window(figure)


font = ('times', 16, 'bold')
title = Label(main, text='Identifying Bone Tumor using X-Ray Images')
title.config(bg='darkviolet', fg='gold')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
output_frame = Frame(main, bg='turquoise')
output_frame.place(x=50, y=120, width=800, height=350)
text = Text(output_frame, height=20, width=100, wrap=WORD)
scroll = Scrollbar(output_frame, orient=VERTICAL, command=text.yview)
text.configure(yscrollcommand=scroll.set)
text.pack(side=LEFT, fill=BOTH, expand=True)
scroll.pack(side=RIGHT, fill=tkinter.Y)
text.config(font=font1)


font1 = ('times', 12, 'bold')
uploadButton = Button(main, text="Upload Tumor X-Ray Images Dataset", command=uploadDataset)
uploadButton.place(x=50,y=550)
uploadButton.config(font=font1)  

preprocessButton = Button(main, text="Dataset Preprocessing & Features Extraction", command=datasetPreprocessing)
preprocessButton.place(x=430,y=550)
preprocessButton.config(font=font1)

cnnButton = Button(main, text="Trained SVM Bone Tumor Detection Model", command=runSVM)
cnnButton.place(x=810,y=550)
cnnButton.config(font=font1) 

cnnButton = Button(main, text="Trained CNN Bone Tumor Detection Model", command=trainTumorDetectionModel)
cnnButton.place(x=50,y=600)
cnnButton.config(font=font1) 

resnetButton = Button(main, text="Trained ResNet50 Model", command=trainResNet50Model)
resnetButton.place(x=430,y=600)
resnetButton.config(font=font1)

efficientButton = Button(main, text="Trained EfficientNet Model", command=trainEfficientNetModel)
efficientButton.place(x=810,y=600)
efficientButton.config(font=font1)

mobilenetButton = Button(main, text="Trained MobileNetV2 Model", command=trainMobileNetV2Model)
mobilenetButton.place(x=50,y=650)
mobilenetButton.config(font=font1)

classifyButton = Button(main, text="Bone Tumor Segmentation & Classification", command=tumorClassification)
classifyButton.place(x=430,y=650)
classifyButton.config(font=font1)

graphButton = Button(main, text="Bone Tumor Model Training Graph", command=graph)
graphButton.place(x=810,y=650)
graphButton.config(font=font1)

graphButton = Button(main, text="Comparison Graph", command=accgraph)
graphButton.place(x=430,y=700)
graphButton.config(font=font1)

main.config(bg='turquoise')
main.mainloop()
