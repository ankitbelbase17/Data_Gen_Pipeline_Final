"""
Try-On Rename Script
=====================
Moves successfully evaluated try-on images (`*_correct.png`) to their final destination
in dataset_ultimate/.../tryon_image/ and removes the associated _correct label.

Images labeled as NOT SUCCESS (`*_incorrect.png` and `*_incorrect.json`) are left 
in the temporary generation folder to be picked up by the generator in the next iteration.
"""

import os
import shutil

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
    parser.add_argument("--dataset_v3_dir", type=str, required=True, help="Absolute path to dataset_v3")
    parser.add_argument("--dataset_end_dir", type=str, required=True, help="Path to end dataset")
    parser.add_argument("--iteration", type=int, default=1, help="Which iteration we are in")
    args = parser.parse_args()
    
    ROOT_DIR = args.root_dir
    dataset_v3_dir = args.dataset_v3_dir
    dataset_end_dir = args.dataset_end_dir

    temp_dir = os.path.join(dataset_end_dir, "tryon_generated")

    if not os.path.exists(temp_dir):
        print(f"Warning: {temp_dir} does not exist.")
        return

    difficulties = ["easy", "medium", "hard"]
    genders = ["male", "female"]

    total_moved = 0
    total_left = 0

    for diff in difficulties:
        for gender in genders:
            src_dir = os.path.join(temp_dir, diff, gender)
            dest_tryon = os.path.join(dataset_end_dir, "correct", diff, gender, "tryon_image")
            dest_cloth = os.path.join(dataset_end_dir, "correct", diff, gender, "cloth_image")
            dest_person = os.path.join(dataset_end_dir, "correct", diff, gender, "initial_person_image")
            
            src_cloth_dir = os.path.join(dataset_v3_dir, "dataset_ultimate", diff, gender, "cloth_image")
            src_person_dir = os.path.join(dataset_v3_dir, "dataset_ultimate", diff, gender, "initial_person_image")

            if not os.path.exists(src_dir):
                continue

            os.makedirs(dest_tryon, exist_ok=True)
            os.makedirs(dest_cloth, exist_ok=True)
            os.makedirs(dest_person, exist_ok=True)
            
            import glob
            
            # Use ThreadPoolExecutor to run the file moves concurrently
            from concurrent.futures import ThreadPoolExecutor
            
            def move_file(file_name):
                nonlocal total_moved, total_left
                src_file = os.path.join(src_dir, file_name)
                
                if file_name.endswith("_correct.png"):
                    original_name = file_name.replace("_correct.png", ".png")
                    
                    # original_name = e.g., mh_000001_e01_mc_000001_daura_suruwal.png
                    parts = original_name.replace(".png", "").split("_")
                    if len(parts) >= 3:
                        person_name = f"{parts[0]}_{parts[1]}_{parts[2]}.png"
                    else:
                        person_name = f"{parts[0]}_{parts[1]}.png" # Should not be hit anymore
                        
                    # original name is like mh_000001_e01_mc_000001_daura_suruwal.png
                    original_base = original_name[:-4]
                    parts = original_base.split("_")
                    if len(parts) >= 3:
                        person_base = f"{parts[0]}_{parts[1]}_{parts[2]}"
                        person_name = f"{person_base}.png"
                        
                        v3_person = os.path.join(src_person_dir, person_name)
                        ult_person = os.path.join(dest_person, person_name)
                        if os.path.exists(v3_person) and not os.path.exists(ult_person):
                            shutil.copy2(v3_person, ult_person)
                            
                        # Search for matching cloth image in original dataset_ultimate
                        full_cloth_path = os.path.join(src_cloth_dir, original_name)
                        if os.path.exists(full_cloth_path):
                            ult_cloth = os.path.join(dest_cloth, original_name)
                            if not os.path.exists(ult_cloth):
                                shutil.copy2(full_cloth_path, ult_cloth)
                                
                            dest_file_long = os.path.join(dest_tryon, original_name)
                            shutil.move(src_file, dest_file_long)
                        else:
                            # Fallback if no matching cloth found (shouldn't happen)
                            dest_file = os.path.join(dest_tryon, original_name)
                            shutil.move(src_file, dest_file)
                    else:
                        dest_file = os.path.join(dest_tryon, original_name)
                        shutil.move(src_file, dest_file)
                    
                    total_moved += 1
                    
                    json_file = file_name.replace("_correct.png", "_correct.json")
                    json_path = os.path.join(src_dir, json_file)
                    if os.path.exists(json_path):
                        os.remove(json_path)
                        
                elif file_name.endswith("_incorrect.png"):
                    total_left += 1
                    
                    incorrect_dest_tryon = os.path.join(dataset_end_dir, "incorrect", diff, gender, "tryon_image")
                    incorrect_dest_person = os.path.join(dataset_end_dir, "incorrect", diff, gender, "initial_person_image")
                    incorrect_dest_cloth = os.path.join(dataset_end_dir, "incorrect", diff, gender, "cloth_image")
                    
                    os.makedirs(incorrect_dest_tryon, exist_ok=True)
                    os.makedirs(incorrect_dest_person, exist_ok=True)
                    os.makedirs(incorrect_dest_cloth, exist_ok=True)
                    
                    original_name = file_name.replace("_incorrect.png", ".png")
                    parts = original_name.replace(".png", "").split("_")
                    if len(parts) >= 3:
                        person_base = f"{parts[0]}_{parts[1]}_{parts[2]}"
                        person_name = f"{person_base}.png"
                        
                        v3_person = os.path.join(src_person_dir, person_name)
                        ult_person = os.path.join(incorrect_dest_person, person_name)
                        if os.path.exists(v3_person) and not os.path.exists(ult_person):
                            shutil.copy2(v3_person, ult_person)
                            
                        full_cloth_path = os.path.join(src_cloth_dir, original_name)
                        if os.path.exists(full_cloth_path):
                            ult_cloth = os.path.join(incorrect_dest_cloth, original_name)
                            if not os.path.exists(ult_cloth):
                                shutil.copy2(full_cloth_path, ult_cloth)
                                
                    shutil.copy2(src_file, os.path.join(incorrect_dest_tryon, file_name))
                    
                    json_file = file_name.replace("_incorrect.png", "_incorrect.json")
                    src_json = os.path.join(src_dir, json_file)
                    if os.path.exists(src_json):
                        shutil.copy2(src_json, os.path.join(incorrect_dest_tryon, json_file))

            with ThreadPoolExecutor(max_workers=32) as executor:
                executor.map(move_file, os.listdir(src_dir))

    print("\n--- Summary ---")
    print(f"Total images moved to ultimate directory: {total_moved}")
    print(f"Total incorrect images remaining in generated: {total_left}")

if __name__ == "__main__":
    main()
