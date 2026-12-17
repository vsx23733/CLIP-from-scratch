import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

shape_choice = ["circle", "square", "triangle"]
color_choice = ["red", "green", "blue", "yellow"]
direction_choice = ["left", "right", "up", "down"]

def generate_colored_image(distance=22.5, dim=64, 
                           circle_radius = 10):

    img = Image.new("RGBA", (dim, dim), color=(0,0,0,0))
    draw_1 = ImageDraw.Draw(img)
    draw_2 = ImageDraw.Draw(img)

    shape_random_pick = [shape_choice[np.random.randint(0, 3)], shape_choice[np.random.randint(0, 3)]]
    color_random_pick = [color_choice[np.random.randint(0, 4)], color_choice[np.random.randint(0, 4)]]
    random_direction = direction_choice[np.random.randint(0, 4)]

    if shape_random_pick[0] == "circle":     
        draw_1.circle(
            xy=[32, 32], 
            radius=circle_radius, 
            outline="black",
            fill=color_random_pick[0],
            width=0
        )

    elif shape_random_pick[0] == "square":
        draw_1.rectangle(
            xy=[(22, 22), (42, 42)],
            fill=color_random_pick[0],
            outline="black",
            width=0
        )

    elif shape_random_pick[0] == "triangle":
        draw_1.polygon(
            xy=[(32, 22), (22, 42), (42, 42)],
            fill=color_random_pick[0],
            outline="black",
            width=0
        )

    else :
        raise ValueError

    if random_direction == "right" : 

        if shape_random_pick[1] == "circle":     
                draw_2.circle(
                    xy=[32 - distance, 32], 
                    radius=circle_radius, 
                    outline="black",
                    fill=color_random_pick[1],
                    width=0
                )
        
        elif shape_random_pick[1] == "square":
                draw_2.rectangle(
                    xy=[(22 - distance, 22), (42 - distance, 42)],
                    fill=color_random_pick[1],
                    outline="black",
                    width=0
                )
        
        elif shape_random_pick[1] == "triangle":
                draw_2.polygon(
                    xy=[(32 - distance, 22), (22 - distance, 42), (42 - distance, 42)],
                    fill=color_random_pick[1],
                    outline="black",
                    width=0
                )

    elif random_direction == "left" : 
    
            if shape_random_pick[1] == "circle":     
                    draw_2.circle(
                        xy=[32 + distance, 32], 
                        radius=circle_radius, 
                        outline="black",
                        fill=color_random_pick[1],
                        width=0
                    )
            
            elif shape_random_pick[1] == "square":
                    draw_2.rectangle(
                        xy=[(22 + distance, 22), (42 + distance, 42)],
                        fill=color_random_pick[1],
                        outline="black",
                        width=0
                    )
            
            elif shape_random_pick[1] == "triangle":
                    draw_2.polygon(
                        xy=[(32 + distance, 22), (22 + distance, 42), (42 + distance, 42)],
                        fill=color_random_pick[1],
                        outline="black",
                        width=0
                    )  

    elif random_direction == "up" : 
        
                if shape_random_pick[1] == "circle":     
                        draw_2.circle(
                            xy=[32, 32 + distance], 
                            radius=circle_radius, 
                            outline="black",
                            fill=color_random_pick[1],
                            width=0
                        )
                
                elif shape_random_pick[1] == "square":
                        draw_2.rectangle(
                            xy=[(22, 22 + distance), (42, 42 + distance)],
                            fill=color_random_pick[1],
                            outline="black",
                            width=0
                        )
                
                elif shape_random_pick[1] == "triangle":
                        draw_2.polygon(
                            xy=[(32, 22 + distance), (22, 42 + distance), (42, 42 + distance)],
                            fill=color_random_pick[1],
                            outline="black",
                            width=0
                        )  

    elif random_direction == "down" : 
            
                    if shape_random_pick[1] == "circle":     
                            draw_2.circle(
                                xy=[32, 32 - distance], 
                                radius=circle_radius, 
                                outline="black",
                                fill=color_random_pick[1],
                                width=0
                            )
                    
                    elif shape_random_pick[1] == "square":
                            draw_2.rectangle(
                                xy=[(22, 22 - distance), (42, 42 - distance)],
                                fill=color_random_pick[1],
                                outline="black",
                                width=0
                            )
                    
                    elif shape_random_pick[1] == "triangle":
                            draw_2.polygon(
                                xy=[(32, 22 - distance), (22, 42 - distance), (42, 42 - distance)],
                                fill=color_random_pick[1],
                                outline="black",
                                width=0
                            )  
    

    description = f"a {color_random_pick[0]} {shape_random_pick[0]} {random_direction} of a {color_random_pick[1]} {shape_random_pick[1]}"
    return img, {
           "caption": description,
           "shape_1": shape_random_pick[0],
           "shape_2": shape_random_pick[1], 
           "color_1": color_random_pick[0],
           "color_2": color_random_pick[1], 
           "relationship": random_direction
    }

def generate_dataset(n=100000, root="clip_dataset", seed=0):
       np.random.seed(seed)
       image_dataset = {}
       folder = os.path.join(root, "images")
       os.makedirs(folder, exist_ok=True)
       for i in range(n):
            random_image, metadata = generate_colored_image()
            filename = f"image_{i}.png"
            random_image.save(os.path.join(folder, filename))
            image_dataset[filename] = metadata

       # Save the captions / ground truth next to the images
       with open(os.path.join(root, "metadata.json"), "w") as f:
            json.dump(image_dataset, f)


if __name__ == "__main__":
       generate_dataset()