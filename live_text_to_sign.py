import cv2
import os

# Folder containing your images
DATASET_IMAGES = r"D:\A  DRIVE\programming\text to sign 2\dataset_images"

# Vocabulary - list of words that have images
vocab = ["HELLO", "LOVE"]

# How long to show each image (ms)
DISPLAY_TIME = 800  # 800ms = 0.8 seconds per word

while True:
    sentence = input("Enter a sentence (type 'exit' to quit): ").strip()
    if sentence.lower() == "exit":
        break

    words = sentence.strip().upper().split()

    for word in words:
        if word not in vocab:
            print(f"❌ No image for '{word}'. Skipping...")
            continue

        img_path = os.path.join(DATASET_IMAGES, f"{word.lower()}.jpg")
        if not os.path.exists(img_path):
            print(f"❌ Image file missing for '{word}' ({img_path})")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ Failed to read image '{img_path}'")
            continue

        cv2.namedWindow("Sign Language", cv2.WINDOW_NORMAL)
        cv2.imshow("Sign Language", img)
        cv2.waitKey(DISPLAY_TIME)  # show for DISPLAY_TIME milliseconds

cv2.destroyAllWindows()
