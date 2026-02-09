from tkinter import *
from pickle import load
import pandas as pd
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

data = pd.read_csv("cs3_jan26.csv")
x = data[["exp"]]
y = data["sal"]

root = Tk()
root.title("Salary Predictor by Tanvi")
root.geometry("800x500+0+0")
root.configure(bg="darkslategray")

file = open("cs3_model.pkl","rb")
model, pf = load(file)
file.close()

def find():
	try:
		exp = int(ent_exp.get())
		exp_pf = pf.transform([[exp]])
		sal = model.predict(exp_pf)
		msg = "Your Salary is " + str(round(sal[0],2)) + " Lacs"
		lab_msg.configure(text=msg, fg="lightgreen")
		ent_exp.delete(0,END)
	except ValueError:
		msg = "Please enter numbers only!"
		ent_exp.delete(0,END)
		lab_msg.configure(text=msg, fg="darkred")

lab_header = Label(root, text="Salary Predictor", font=("Times New Roman",20,"bold"), bg="darkslategray")

graph_frame = Frame(root, bg="floralwhite", bd=0.1)
graph_frame.pack(pady=10)

fig = Figure(figsize=(5,4))
ax = fig.add_subplot(111)

x_sorted = np.sort(x.values, axis=0)
x_pf = pf.transform(x_sorted)

ax.scatter(x, y)
ax.plot(x_sorted, model.predict(x_pf))

ax.set_xlabel("Experience")
ax.set_ylabel("Salary(Lacs)")
ax.set_facecolor("floralwhite")
ax.set_title("Experience vs Salary Trend")

canvas = FigureCanvasTkAgg(fig, master=graph_frame)
canvas.draw()
canvas.get_tk_widget().pack(pady=10, padx=10)

lab_ent = Label(root, text="Enter Experience", font=("Calibri",20,"bold"), bg="darkslategray")
ent_exp = Entry(root, font=("Calibri",15,"bold"))
btn_sub = Button(root, text="SUBMIT", command=find, font=("Calibri",20,"bold"), bg="aquamarine4")
lab_msg = Label(root, text="", font=("Calibri",20,"bold"), bg="darkslategray")

lab_header.pack(pady=5)
lab_ent.pack(pady=5)
ent_exp.pack(pady=5)
btn_sub.pack(pady=5)
lab_msg.pack(pady=5)

root.mainloop()