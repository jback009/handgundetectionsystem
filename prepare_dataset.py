import os
import shutil
import random
from collections import defaultdict
import xml.etree.ElementTree as ET

def prepare_dataset(images_dir1, annotations_dir1, images_dir2, annotations_dir2, output_dir):
    """
    Combine two datasets and split into train/val/test with 80/10/10 ratio per class
    """
    # Create output directories
    os.makedirs(os.path.join(output_dir, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images', 'val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images', 'test'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'test'), exist_ok=True)
    
    # Define class mappings
    class_mapping = {
        'billete': 'non_weapon',
        'smartphone': 'non_weapon', 
        'tarjeta': 'non_weapon',
        'monedero': 'non_weapon',
        'knife': 'weapon',
        'pistol': 'weapon',
        'pistola': 'weapon',
        'sharpenKnife': 'weapon'
    }
    
    # Collect all files by class
    class_files = defaultdict(list)
    
    # Process first dataset
    print("Processing first dataset...")
    for img_file in os.listdir(images_dir1):
        if img_file.endswith(('.jpg', '.jpeg', '.png')):
            class_name, is_weapon = parse_class_from_filename(img_file, class_mapping)
            xml_file = os.path.splitext(img_file)[0] + '.xml'
            xml_path = os.path.join(annotations_dir1, xml_file)
            
            if os.path.exists(xml_path):
                class_files[class_name].append((img_file, xml_file, images_dir1, annotations_dir1))
    
    # Process second dataset
    print("Processing second dataset...")
    for img_file in os.listdir(images_dir2):
        if img_file.endswith(('.jpg', '.jpeg', '.png')):
            class_name, is_weapon = parse_class_from_filename(img_file, class_mapping)
            xml_file = os.path.splitext(img_file)[0] + '.xml'
            xml_path = os.path.join(annotations_dir2, xml_file)
            
            if os.path.exists(xml_path):
                class_files[class_name].append((img_file, xml_file, images_dir2, annotations_dir2))
    
    print(f"Found {sum(len(files) for files in class_files.values())} total images")
    for class_name, files in class_files.items():
        print(f"Class {class_name}: {len(files)} images")
    
    # Split each class into train/val/test (80/10/10)
    for class_name, files in class_files.items():
        random.shuffle(files)
        total = len(files)
        train_end = int(0.8 * total)
        val_end = train_end + int(0.1 * total)
        
        train_files = files[:train_end]
        val_files = files[train_end:val_end]
        test_files = files[val_end:]
        
        # Copy files to respective directories
        copy_files(train_files, output_dir, 'train', class_name)
        copy_files(val_files, output_dir, 'val', class_name)
        copy_files(test_files, output_dir, 'test', class_name)
    
    # Create dataset.yaml file for YOLO training
    create_yaml_config(output_dir, list(class_mapping.keys()))
    
    print("Dataset preparation complete!")

def parse_class_from_filename(filename, class_mapping):
    """Parse class from filename"""
    filename_lower = filename.lower()
    
    for class_name in class_mapping.keys():
        if class_name in filename_lower:
            return class_name, class_mapping[class_name] == 'weapon'
    
    # Default to knife if no class found
    return 'knife', True

def copy_files(files, output_dir, split, class_name):
    """Copy image and annotation files to output directory"""
    for img_file, xml_file, img_dir, xml_dir in files:
        # Copy image
        img_src = os.path.join(img_dir, img_file)
        img_dst = os.path.join(output_dir, 'images', split, img_file)
        shutil.copy2(img_src, img_dst)
        
        # Convert XML to YOLO format and copy
        xml_src = os.path.join(xml_dir, xml_file)
        txt_file = os.path.splitext(img_file)[0] + '.txt'
        txt_dst = os.path.join(output_dir, 'labels', split, txt_file)
        convert_xml_to_yolo(xml_src, txt_dst, class_name)

def convert_xml_to_yolo(xml_path, txt_path, class_name):
    """Convert XML annotation to YOLO format"""
    # Define class to ID mapping
    class_to_id = {
        'billete': 0,
        'smartphone': 1,
        'tarjeta': 2,
        'monedero': 3,
        'knife': 4,
        'pistol': 5,
        'pistola': 6,
        'sharpenKnife': 7
    }
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Get image dimensions
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        
        with open(txt_path, 'w') as f:
            for obj in root.findall('object'):
                name = obj.find('name').text
                bndbox = obj.find('bndbox')
                
                # Use the class from filename if object name is generic
                if name in ['object', 'weapon', 'non_weapon']:
                    class_id = class_to_id[class_name]
                else:
                    class_id = class_to_id.get(name, class_to_id[class_name])
                
                xmin = int(bndbox.find('xmin').text)
                ymin = int(bndbox.find('ymin').text)
                xmax = int(bndbox.find('xmax').text)
                ymax = int(bndbox.find('ymax').text)
                
                # Convert to YOLO format (normalized center x, center y, width, height)
                x_center = (xmin + xmax) / 2 / width
                y_center = (ymin + ymax) / 2 / height
                w = (xmax - xmin) / width
                h = (ymax - ymin) / height
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                
    except Exception as e:
        print(f"Error converting {xml_path}: {e}")

def create_yaml_config(output_dir, class_names):
    """Create YOLO dataset configuration file"""
    config_content = f"""# Dataset configuration
path: {os.path.abspath(output_dir)}
train: images/train
val: images/val
test: images/test

# Classes
names:
  0: billete
  1: smartphone
  2: tarjeta
  3: monedero
  4: knife
  5: pistol
  6: pistola
  7: sharpenKnife
"""
    
    with open(os.path.join(output_dir, 'dataset.yaml'), 'w') as f:
        f.write(config_content)

if __name__ == "__main__":
    # Define paths
    images_dir1 = "~/Sohas_weapon-Detection/images"
    annotations_dir1 = "~/Sohas_weapon-Detection/annotations/xmls"
    images_dir2 = "~/Sohas_weapon-Detection/images_test"
    annotations_dir2 = "~/Sohas_weapon-Detection/annotations_test/xmls"
    output_dir = "~/Sohas_weapon-Detection/combined_dataset"
    
    # Expand user paths
    images_dir1 = os.path.expanduser(images_dir1)
    annotations_dir1 = os.path.expanduser(annotations_dir1)
    images_dir2 = os.path.expanduser(images_dir2)
    annotations_dir2 = os.path.expanduser(annotations_dir2)
    output_dir = os.path.expanduser(output_dir)
    
    prepare_dataset(images_dir1, annotations_dir1, images_dir2, annotations_dir2, output_dir)