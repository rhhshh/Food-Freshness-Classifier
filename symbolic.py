import os
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(BASE_DIR, "Test")
print("Dataset path:", path)

def load_image(path):
   img = cv2.imread(path)
   return cv2.resize(img, (200, 200 * img.shape[0] // img.shape[1]))


def get_food_mask(image):
   h, w = image.shape[:2]
   mask = np.zeros((h, w), np.uint8) #creates a 2D array
   #GrabCut needs 65 float values
   background = np.zeros((1, 65), np.float64)
   foreground = np.zeros((1, 65), np.float64)

   #create rectangle of the centre portion of the image so that you can eliminate the background
   rect = (w//10, h//10, w*8//10, h*8//10)
   #update the 2D array using GrabCut
   cv2.grabCut(image, mask, rect, background, foreground, 5, cv2.GC_INIT_WITH_RECT)

   #Note: 0 is def bg
   # 1 is def fg
   # 2 prob bg
   # 3 prob fg
   food = (mask == 1) | (mask == 3)
   if food.mean() < 0.05: #checking if at least 5% is classified as fg, if not make everything the fg
       food = np.ones((h, w), bool)
   return food


def get_features(path):
   image = load_image(path)
   hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

   #covert to hue saturation value from RBG
   h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

   food = get_food_mask(image)

   red = ((h < 6) | (h > 169)) & (s > 70) & (v > 100)
   orange = (h >= 6) & (h < 19) & (s > 70) & (v >= 140)
   yellow = (h >= 19) & (h < 36)
   green = (h >= 36) & (h < 86)
   brown = (h < 26) & (v < 140) & (v >= 55)
   dark = v < 70
   dark_and_brown = dark|brown

   #calculate what percentage of each colour in the centre rectangle of the image
   features = {
       "red": red[food].mean(),
       "orange": orange[food].mean(),
       "yellow": yellow[food].mean(),
       "green": green[food].mean(),
       "brown": brown[food].mean(),
       "dark": dark[food].mean(),
       "dark_and_brown": dark_and_brown[food].mean(),
       "brightness_spread": v[food].std(), #standard deviation of brightness in dif photos.
       # ^low means brightness is similar for the photos
       "saturation_mean": s[food].mean(), #average of saturation
   }

   rows, cols = np.where(food) #finds coordinates of pixels
   #find the smallest rectangle that contains the food pixels
   height = rows.max() - rows.min() + 1
   width = cols.max() - cols.min() + 1
   features["aspect_ratio"] = max(height, width) / min(height, width) #to determine shape type

   #edge detection
   gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) #to greyscale
   blurred = cv2.GaussianBlur(gray, (7, 7), 0) #blur
   edges = cv2.Canny(blurred, 50, 140) #detect edges
   features["edge_density"] = (edges[food] > 0).mean() #percentage of food pixels with edges. higher means more detail/ texture

   # look for circles
   circles = cv2.HoughCircles(
       cv2.medianBlur(gray, 5),
       cv2.HOUGH_GRADIENT,
       dp=1, minDist=40,
       param1=80, param2=40,
       minRadius=30, maxRadius=100
   )
   features["has_circle"] = int(circles is not None) #returns 1 if there are circles
   return features


def to_symbols(features):
   #find the most prominent colour
   colour = "red"
   if features["orange"] > features[colour]:
       colour = "orange"
   if features["yellow"] > features[colour]:
       colour = "yellow"
   if features["green"] > features[colour]:
       colour = "green"
   if features["brown"] > features[colour]:
       colour = "brown"

   #decide the shape
   if features["aspect_ratio"] > 2:
       shape = "elongated"
   elif features["has_circle"] == 1:
       shape = "round"
   else:
       shape = "other"

   #decide the texture
   if features["edge_density"] > 0.15:
       texture = "rough"
   else:
       texture = "smooth"

   #decide how many dark spots there are
   dark_total = features["dark_and_brown"]

   if dark_total > 0.3:
       dark_spots = "high"
   elif dark_total > 0.1:
       dark_spots = "some"
   else:
       dark_spots = "none"

   return {
       "colour": colour,
       "shape": shape,
       "texture": texture,
       "dark_spots": dark_spots
   }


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


def classify_food(f, s):
   c = s["colour"]
   sh = s["shape"]
   t = s["texture"]
   dark = s["dark_spots"]

   # dairy first: pale and smooth
   if f["saturation_mean"] < 60 and f["brightness_spread"] < 25 and t == "smooth":
       return "dairy"

   # elongated things
   if sh == "elongated":
       if c == "yellow":
           return "banana"
       if c == "orange":
           return "carrot"
       if c == "red":
           return "bellpepper"
       if c == "green":
           if t == "rough":
               return "bittergourd"
           if dark == "none":
               return "cucumber"
           return "okra"

   # green things that are not elongated
   if c == "green":
       if t == "smooth":
           return "bellpepper"
       if dark == "none":
           return "spinach"
       return "broccoli"

   # red or brown, rough, with dark spots (must come before strawberry, which is also red and rough)
   if c in ("red", "brown") and t == "rough" and dark != "none":
       return "meat"

   if c == "red":
       if t == "rough":
           return "strawberry"
       if sh == "round":
           return "tomato"
       return "apple"

   if c == "orange":
       if sh == "round":
           return "orange"
       return "mango"

   if c == "yellow":
       if sh == "round":
           return "potato"
       return "mango"

   if c == "brown":
       if sh == "round":
           return "potato"
       return "bread"

   return "unknown"


def classify_freshness(food_label, f, symbols):
   # Fruit
   if food_label in ["banana", "apple", "mango", "orange", "strawberry", "tomato"]:
       if f["dark_and_brown"] > 0.20: return "not fresh"
       if f["brightness_spread"] > 30: return "not fresh"
       return "fresh"

   # Vegetables
   if food_label in ["carrot", "broccoli", "spinach", "cucumber", "okra",
                     "potato", "bittergourd", "bellpepper"]:
       if f["dark_and_brown"] > 0.20: return "not fresh"
       if f["edge_density"] > 0.30: return "not fresh"
       return "fresh"

   # Bread
   if food_label == "bread":
       if f["dark_and_brown"] > 0.30: return "not fresh"
       if symbols["texture"] == "rough": return "not fresh"
       if f["brightness_spread"] > 25: return "not fresh"
       return "fresh"

   # Dairy
   if food_label == "dairy":
       if f["dark"] > 0.20: return "not fresh"
       if symbols["texture"] == "rough": return "not fresh"
       if f["brightness_spread"] > 20: return "not fresh"
       return "fresh"

   # Meat
   if food_label == "meat":
       if f["dark_and_brown"] > 0.45: return "not fresh"
       if symbols["texture"] == "rough": return "not fresh"
       if f["brightness_spread"] > 35: return "not fresh"
       return "fresh"
   return "unknown"


def make_prediction(img_path):
    f = get_features(img_path)
    s = to_symbols(f)
    food = classify_food(f, s)
    group = FOOD_GROUPS[food]
    freshness = classify_freshness(food, f, s)
    return group, food, freshness


def make_eval_csv(folder):
   rows = []
   for root, dirs, files in os.walk(folder):
       for filename in files:
           if filename.lower().endswith((".jpg", ".jpeg", ".png")):
               img_path = os.path.join(root, filename)
               try:
                   group, food, freshness = make_prediction(img_path)
                   rows.append({"filename": filename, "predicted_group": group,
                                "predicted_food": food, "predicted_freshness": freshness})
               except Exception as e:
                   print("Skipping", img_path, ":", e)
   pd.DataFrame(rows).to_csv("symbolic_eval.csv", index=False)
   print("Saved symbolic_eval.csv with", len(rows), "rows")


if __name__ == "__main__":
    # can change sample number below (ex. 03)
    sample = os.path.join(BASE_DIR, "Test/01.jpg")
    result = make_prediction(sample)
    print("Category: " + result[0])
    print("Food: " + result[1])
    print("Freshness: " + result[2])
