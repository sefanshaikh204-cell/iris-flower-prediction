
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import tkinter as tk
from tkinter import messagebox

# 1. Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# 2. Train Machine Learning model
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# 3. Create main window
root = tk.Tk()
root.title("Iris Flower Prediction")
root.geometry("500x650")
root.configure(bg="#F0F4F8")
root.resizable(False, False)

# 4. Heading
heading = tk.Label(
    root,
    text="IRIS FLOWER PREDICTION",
    font=("Arial", 20, "bold"),
    bg="#F0F4F8",
    fg="#17365D"
)
heading.pack(pady=(30, 10))

# Subtitle
subtitle = tk.Label(
    root,
    text="Machine Learning Classification System",
    font=("Arial", 10),
    bg="#F0F4F8",
    fg="#64748B"
)
subtitle.pack(pady=(0, 20))

# 5. Input section
input_frame = tk.Frame(root, bg="white", padx=35, pady=20)
input_frame.pack(padx=35, pady=10)

# Function to create input fields
def create_input(label_text):
    label = tk.Label(
        input_frame,
        text=label_text,
        font=("Arial", 11, "bold"),
        bg="white",
        fg="#334155"
    )
    label.pack(pady=(8, 3))

    entry = tk.Entry(
        input_frame,
        font=("Arial", 12),
        width=25,
        justify="center",
        relief="solid",
        bd=1
    )
    entry.pack(pady=3)

    return entry

# Four input fields
entry1 = create_input("Sepal Length (cm)")
entry2 = create_input("Sepal Width (cm)")
entry3 = create_input("Petal Length (cm)")
entry4 = create_input("Petal Width (cm)")

# 6. Prediction function
def predict_flower():
    try:
        sl = float(entry1.get())
        sw = float(entry2.get())
        pl = float(entry3.get())
        pw = float(entry4.get())

        # Check positive values
        if min(sl, sw, pl, pw) <= 0:
            messagebox.showerror(
                "Input Error",
                "Please enter positive measurements!"
            )
            return

        new_flower = [[sl, sw, pl, pw]]

        result = model.predict(new_flower)
        flower_name = iris.target_names[result[0]]

        result_label.config(
            text="Prediction: " + flower_name.capitalize(),
            fg="#15803D"
        )

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Please enter valid numbers in all boxes!"
        )

# 7. Clear function
def clear_fields():
    entry1.delete(0, tk.END)
    entry2.delete(0, tk.END)
    entry3.delete(0, tk.END)
    entry4.delete(0, tk.END)

    result_label.config(
        text="Prediction will appear here",
        fg="#64748B"
    )

# 8. Buttons section
button_frame = tk.Frame(root, bg="#F0F4F8")
button_frame.pack(pady=15)

predict_button = tk.Button(
    button_frame,
    text="Predict Flower",
    font=("Arial", 11, "bold"),
    bg="#2563EB",
    fg="white",
    activebackground="#1D4ED8",
    activeforeground="white",
    width=15,
    relief="flat",
    cursor="hand2",
    command=predict_flower
)
predict_button.pack(side="left", padx=8, ipady=6)

clear_button = tk.Button(
    button_frame,
    text="Clear",
    font=("Arial", 11, "bold"),
    bg="#64748B",
    fg="white",
    activebackground="#475569",
    activeforeground="white",
    width=10,
    relief="flat",
    cursor="hand2",
    command=clear_fields
)
clear_button.pack(side="left", padx=8, ipady=6)

# 9. Result display
result_label = tk.Label(
    root,
    text="Prediction will appear here",
    font=("Arial", 14, "bold"),
    bg="#F0F4F8",
    fg="#64748B"
)
result_label.pack(pady=15)

# 10. Start application

root.mainloop()
