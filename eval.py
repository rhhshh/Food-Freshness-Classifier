import csv

human_rows = []
symbolic_rows = []
llm_rows = []
ml_rows = []
ground_truth_rows = []

with open("human_eval.csv", "r") as h:
    reader = csv.DictReader(h)
    for row in reader:
        human_rows.append(row)

with open("symbolic_eval.csv", "r") as s:
    reader = csv.DictReader(s)
    for row in reader:
        symbolic_rows.append(row)

with open("llm_eval.csv", "r") as l:
    reader = csv.DictReader(l)
    for row in reader:
        llm_rows.append(row)

with open("ml_eval.csv", "r") as m:
    reader = csv.DictReader(m)
    for row in reader:
        ml_rows.append(row)

with open("ground_truth.csv", "r") as g:
    reader = csv.DictReader(g)
    for row in reader:
        ground_truth_rows.append(row)

total = len(ground_truth_rows)

# human vs ground truth
h_group_correct = 0
h_food_correct = 0
h_fresh_correct = 0

for row_h in human_rows:
    for row_g in ground_truth_rows:
        if row_h["filename"].split(".")[0] == row_g["filename_in_our_test_folder"].split(".")[0]:
            if row_h["group"].lower().strip() == row_g["ingredient_type"].lower().strip():
                h_group_correct += 1
            if row_h["food"].lower().strip() == row_g["ingredient_name"].lower().strip():
                h_food_correct += 1
            if row_h["freshness"].lower().strip() == row_g["freshness_label"].lower().strip():
                h_fresh_correct += 1

# symbolic vs ground truth
s_group_correct = 0
s_food_correct = 0
s_fresh_correct = 0

for row_s in symbolic_rows:
    for row_g in ground_truth_rows:
        if row_s["filename"].split(".")[0] == row_g["filename_in_our_test_folder"].split(".")[0]:
            if row_s["predicted_group"].lower().strip() == row_g["ingredient_type"].lower().strip():
                s_group_correct += 1
            if row_s["predicted_food"].lower().strip() == row_g["ingredient_name"].lower().strip():
                s_food_correct += 1
            if row_s["predicted_freshness"].lower().strip() == row_g["freshness_label"].lower().strip():
                s_fresh_correct += 1

# llm vs ground truth
l_group_correct = 0
l_food_correct = 0
l_fresh_correct = 0

for row_l in llm_rows:
    for row_g in ground_truth_rows:
        if row_l["filename"].split(".")[0] == row_g["filename_in_our_test_folder"].split(".")[0]:
            if row_l["predicted_group"].lower().strip() == row_g["ingredient_type"].lower().strip():
                l_group_correct += 1
            if row_l["predicted_food"].lower().strip() == row_g["ingredient_name"].lower().strip():
                l_food_correct += 1
            if row_l["predicted_freshness"].lower().strip() == row_g["freshness_label"].lower().strip():
                l_fresh_correct += 1

# ml vs ground truth
m_group_correct = 0
m_food_correct = 0
m_fresh_correct = 0

for row_m in ml_rows:
    for row_g in ground_truth_rows:
        if row_m["filename"].split(".")[0] == row_g["filename_in_our_test_folder"].split(".")[0]:
            if row_m["predicted_group"].lower().strip() == row_g["ingredient_type"].lower().strip():
                m_group_correct += 1
            if row_m["predicted_food"].lower().strip() == row_g["ingredient_name"].lower().strip():
                m_food_correct += 1
            if row_m["predicted_freshness"].lower().strip() == row_g["freshness_label"].lower().strip():
                m_fresh_correct += 1


headers = ["Approach", "Food Group Accuracy", "Food Name Accuracy", "Food Freshness Accuracy"]
table_rows = [
    ["Human Baseline", round(100 * h_group_correct / total, 2), round(100 * h_food_correct / total, 2), round(100 * h_fresh_correct / total, 2)],
    ["Symbolic Approach", round(100 * s_group_correct / total, 2), round(100 * s_food_correct / total, 2), round(100 * s_fresh_correct / total, 2) ],
    ["LLM Approach", round(100 * l_group_correct / total, 2), round(100 * l_food_correct / total, 2), round(100 * l_fresh_correct / total, 2)],
    ["ML Approach", round(100 * m_group_correct / total, 2), round(100 * m_food_correct / total, 2), round(100 * m_fresh_correct / total, 2)],
]

# Print header
print(
    f"{headers[0]:<20}"
    f"{headers[1]:<25}"
    f"{headers[2]:<25}"
    f"{headers[3]:<25}"
)

# Print rows
for row in table_rows:
    print(
        f"{row[0]:<20}"
        f"{row[1]:<25}"
        f"{row[2]:<25}"
        f"{row[3]:<25}"
    )
