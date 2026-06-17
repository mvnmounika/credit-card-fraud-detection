import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc
)
from imblearn.under_sampling import RandomUnderSampler
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load and preprocess dataset
file_path = "creditcard.csv"

try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    raise FileNotFoundError(f"File not found: {file_path}")

# Scale Amount column
df["Amount"] = StandardScaler().fit_transform(
    df["Amount"].values.reshape(-1, 1)
)

# Drop Time column
df = df.drop(["Time"], axis=1)

# 2. Balance data
X = df.drop("Class", axis=1)
y = df["Class"]

rus = RandomUnderSampler(random_state=42)
X_res, y_res = rus.fit_resample(X, y)

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_res,
    y_res,
    test_size=0.3,
    random_state=42
)

# 4. Initialize models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),
    "SVM": SVC(
        kernel="linear",
        probability=True
    )
}

# 5. Train and evaluate
accuracies = {}
roc_data = {}
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    print(f"\n{name} Results")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print("Accuracy:", round(acc, 4))

    accuracies[name] = acc
    roc_data[name] = (fpr, tpr, roc_auc)
    trained_models[name] = model

# 6. Plot Accuracy Comparison
plt.figure(figsize=(8, 4))

sns.barplot(
    x=list(accuracies.keys()),
    y=list(accuracies.values())
)

plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0.85, 1.0)

plt.show()

# 7. Plot ROC Curve
plt.figure(figsize=(8, 6))

for name, (fpr, tpr, roc_auc) in roc_data.items():
    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {roc_auc:.2f})"
    )

plt.plot([0, 1], [0, 1], "k--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid()

plt.show()

# 8. Mock alert function
def send_alert_email_and_sms(email, phone, message):

    print(f"\nSending Email to: {email}")
    print("Subject: Fraud Alert Notification")
    print(f"Message: {message}")

    print(f"\nSending SMS to: {phone}")
    print(f"Message: {message}")


# 9. PIN verification simulation
CORRECT_PIN = 1234
MAX_ATTEMPTS = 2


def simulate_transaction(
    model_name="Random Forest",
    email="amounik60@gmail.com",
    phone="7993426100"
):

    print("\nTransaction Initiated")

    attempts = 0

    while attempts < MAX_ATTEMPTS:

        try:
            entered_pin = int(
                input("Enter your 4-digit PIN: ")
            )
        except ValueError:
            print("Invalid PIN.")
            continue

        if entered_pin == CORRECT_PIN:

            print(
                f"PIN Verified. Checking transaction with {model_name}"
            )

            model = trained_models[model_name]

            legit_indices = y_test[y_test == 0].index

            random_index = np.random.choice(
                legit_indices
            )

            sample = X_test.loc[[random_index]]

            true_label = y_test.loc[random_index]

            prediction = model.predict(sample)[0]

            print(
                f"Model Prediction: "
                f"{'Fraud' if prediction == 1 else 'Legitimate'}"
            )

            print(
                f"True Label: "
                f"{'Fraud' if true_label == 1 else 'Legitimate'}"
            )

            if prediction == 1:

                print("Fraud Detected!")

                send_alert_email_and_sms(
                    email,
                    phone,
                    "Fraudulent transaction detected on your account."
                )

            else:
                print("Transaction is legitimate.")

            return

        else:

            attempts += 1

            print(
                f"Incorrect PIN. Attempt "
                f"{attempts}/{MAX_ATTEMPTS}"
            )

    print("Too many incorrect PIN attempts!")

    send_alert_email_and_sms(
        email,
        phone,
        "Multiple incorrect PIN attempts detected on your account."
    )


# 10. Run transaction simulation
simulate_transaction(model_name="Random Forest")