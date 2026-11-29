import csv
import ollama
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(BASE_DIR, "Test")
print("Dataset path:", path)

FOOD_GROUPS = {
   "apple": "fruit", "banana": "fruit", "mango": "fruit",
   "orange": "fruit", "strawberry": "fruit",
   "bellpepper": "vegetable",
   "bittergourd": "vegetable", "broccoli": "vegetable",
   "carrot": "vegetable", "cucumber": "vegetable",
   "okra": "vegetable", "potato": "vegetable",
   "spinach": "vegetable", "tomato": "vegetable",
   "dairy": "dairy", "meat": "meat", "bread": "bread",
}

PROMPT = {"SINGLE PROMPT"}

def predict(image_path):

    response = ollama.chat(
        model="gemma4:e4b",
        messages=[{"role": "user", "content": PROMPT, "images": [image_path]}])

    raw_output = response["message"]["content"].strip().lower()

    if "apple" in raw_output:
        food = "apple"
    elif "banana" in raw_output:
        food = "banana"
    elif "mango" in raw_output:
        food = "mango"
    elif "orange" in raw_output:
        food = "orange"
    elif "strawberry" in raw_output:
        food = "strawberry"
    elif "bell pepper" in raw_output:
        food = "bellpepper"
    elif "broccoli" in raw_output:
        food = "broccoli"
    elif "bitter gourd" in raw_output:
        food = "bittergourd"
    elif "carrot" in raw_output:
        food = "carrot"
    elif "cucumber" in raw_output:
        food = "cucumber"
    elif "okra" in raw_output:
        food = "okra"
    elif "potato" in raw_output:
        food = "potato"
    elif "spinach" in raw_output:
        food = "spinach"
    elif "tomato" in raw_output:
        food = "tomato"
    elif "dairy" in raw_output:
        food = "dairy"
    elif "meat" in raw_output:
        food = "meat"
    elif "bread" in raw_output:
        food = "bread"
    else:
        food = "UNKNOWN"

    if "not fresh" in raw_output:
        freshness = "not fresh"
    elif "fresh" in raw_output:
        freshness = "fresh"
    else:
        freshness = "INVALID"

    group = FOOD_GROUPS.get(food, "UNKNOWN")
    return group, food, freshness, raw_output

def make_eval_csv(folder):
   rows = []
   for root, dirs, files in os.walk(folder):
       for filename in files:
           if filename.lower().endswith((".jpg", ".jpeg", ".png")):
               img_path = os.path.join(root, filename)
               try:
                   group, food, freshness, raw = predict(img_path)
                   rows.append({"filename": filename, "predicted_group": group,
                                "predicted_food": food, "predicted_freshness": freshness})
               except Exception as e:
                   print("Skipping", img_path, ":", e)
   pd.DataFrame(rows).to_csv("llm_eval.csv", index=False)
   print("Saved llm_eval.csv with", len(rows), "rows")

if __name__ == "__main__":
    make_eval_csv(path)
    image = "Test/01.jpg"
    prediction = predict(image)
    print("Prediction:", prediction)
