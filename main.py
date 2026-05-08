import streamlit as st
import cv2
import numpy as np
from keras.models import Sequential, load_model
from keras.applications.inception_v3 import preprocess_input
from keras.preprocessing import image
from keras.layers import GlobalAveragePooling2D, Dense
from glob import glob
import os
from PIL import Image

# Load pre-trained face detector
face_cascade = cv2.CascadeClassifier('C:/transfer learning project/haarcascades/haarcascade_frontalface_alt.xml')

# Load InceptionV3 model and dog names
DOG_NAMES = [item[20:-1] for item in sorted(glob("C:/transfer learning project/dogImages/train/*/"))]
DOG_NAMES = [name.split('.')[-1] for name in DOG_NAMES]  # Extract names if they have "095.Kuvasz" format

InceptionV3_model = Sequential()
InceptionV3_model.add(GlobalAveragePooling2D(input_shape=(5, 5, 2048)))
InceptionV3_model.add(Dense(170, activation='relu'))
InceptionV3_model.add(Dense(133, activation='softmax'))
InceptionV3_model.load_weights('saved_models/weights.best.InceptionV3_model.hdf5')

# Dog breed characteristics dictionary
dog_breed_characteristics = {
    "Affenpinscher": {
    "description": "The Affenpinscher is a small, sturdy, and playful breed with a distinctive monkey-like face. They are known for their bold and lively personalities, making them great companions.",
    "food": "High-quality small breed dog food with protein sources like chicken or fish, healthy fats from fish oil, and added vitamins and minerals to support overall health and joint mobility.",
    "price": "₹66,400"
},
"Afghan_hound": {
    "description": "The Afghan Hound is an elegant and independent breed with a long, silky coat. Known for their grace and speed, they excel in agility and make excellent show dogs.",
    "food": "Premium dog food with high-quality protein sources like lamb or chicken, omega-3 and omega-6 fatty acids for coat health, and antioxidants and vitamins like A and E for skin health and overall vitality.",
    "price": "₹83,000"
},
"Airedale_terrier": {
    "description": "The Airedale Terrier is the largest of all terriers, known for its intelligence, loyalty, and versatility. They make excellent family pets and are skilled in hunting and guarding.",
    "food": "A high-protein diet with chicken or beef as primary ingredients, along with vegetables and fruits for fiber, vitamins, and antioxidants.",
    "price": "₹45,000"
},
"Akita": {
    "description": "The Akita is a large, powerful, and courageous breed known for its loyalty and protective nature. They are excellent guard dogs and companions for active families.",
    "food": "A protein-rich diet with lamb, chicken, or fish as the primary ingredients, along with healthy fats for coat and skin health.",
    "price": "₹95,000"
},
"Alaskan_malamute": {
    "description": "The Alaskan Malamute is a strong and independent working dog known for its endurance and ability to pull heavy loads. They are friendly but require consistent training.",
    "food": "High-quality protein sources like chicken or beef, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹1,20,000"
},
"American_eskimo_dog": {
    "description": "The American Eskimo Dog is a small to medium-sized breed known for its fluffy white coat and intelligence. They are friendly, playful, and excel in dog sports.",
    "food": "A balanced diet with protein from chicken or turkey, healthy fats from fish oil, and vitamins for skin and coat health.",
    "price": "₹60,000"
},
"American_foxhound": {
    "description": "The American Foxhound is a friendly and energetic breed known for its hunting abilities. They are loyal and make excellent companions for active families.",
    "food": "A high-protein diet with lamb or chicken, along with vegetables for fiber and antioxidants.",
    "price": "₹40,000"
},
"American_staffordshire_terrier": {
    "description": "The American Staffordshire Terrier is a strong, muscular, and loyal breed. They are known for their courage and make excellent family pets when properly trained.",
    "food": "Protein-rich food with chicken or beef as the main ingredient, along with vegetables for fiber and antioxidants.",
    "price": "₹50,000"
},
"American_water_spaniel": {
    "description": "The American Water Spaniel is a versatile and energetic breed that excels in hunting and retrieving. They are intelligent and make great companions for active families.",
    "food": "A high-protein diet with chicken or fish, along with omega-3 fatty acids for joint health.",
    "price": "₹55,000"
},
"Anatolian_shepherd_dog": {
    "description": "The Anatolian Shepherd Dog is a large and powerful breed, originally bred to protect livestock. They are independent and protective, making them excellent guard dogs.",
    "food": "High-quality protein sources like lamb or chicken, with added vitamins and minerals for joint health and endurance.",
    "price": "₹80,000"
},
"Australian_cattle_dog": {
    "description": "The Australian Cattle Dog is an intelligent and energetic breed, known for its herding abilities. They are loyal and thrive in active environments.",
    "food": "A high-protein diet with chicken or beef as the primary ingredients, along with vegetables and fruits for vitamins and fiber.",
    "price": "₹40,000"
},
"Australian_shepherd": {
    "description": "The Australian Shepherd is a highly intelligent and energetic breed, known for its herding skills. They are loyal, active, and make great companions for active families.",
    "food": "Protein-rich food with chicken, lamb, or fish, along with healthy fats for coat and joint health.",
    "price": "₹65,000"
},
"Australian_terrier": {
    "description": "The Australian Terrier is a small, lively, and confident breed. They are known for their bold personalities and make excellent companions for active individuals.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and essential nutrients.",
    "price": "₹30,000"
},
"Basenji": {
    "description": "The Basenji is a small to medium-sized breed known for its unique ability to ‘yodel’ instead of barking. They are independent and intelligent, making them excellent companions for experienced dog owners.",
    "food": "A high-protein diet with chicken, beef, or lamb, and omega fatty acids for skin and coat health.",
    "price": "₹50,000"
},
"Basset_hound": {
    "description": "The Basset Hound is a laid-back and affectionate breed known for its long ears and droopy eyes. They are excellent scent hounds and make great family pets.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹45,000"
},
"Beagle": {
    "description": "The Beagle is a small to medium-sized breed known for its friendly nature and excellent scenting abilities. They are energetic, loyal, and make great family pets.",
    "food": "A protein-rich diet with chicken, lamb, or fish, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹35,000"
},
"Bearded_collie": {
    "description": "The Bearded Collie is an energetic and affectionate breed known for its long, flowing coat. They are intelligent and make great companions for active families.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for coat and skin health.",
    "price": "₹55,000"
},
"Beauceron": {
    "description": "The Beauceron is a large, intelligent, and protective breed known for its herding abilities. They are loyal and require consistent training and socialization.",
    "food": "A high-protein diet with chicken or lamb as the main ingredient, along with vegetables and fruits for fiber.",
    "price": "₹85,000"
},
"Bedlington_terrier": {
    "description": "The Bedlington Terrier is a small, energetic breed known for its distinctive lamb-like appearance. They are intelligent, friendly, and make excellent companions.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and essential vitamins.",
    "price": "₹50,000"
},
"Belgian_malinois": {
    "description": "The Belgian Malinois is a highly intelligent and energetic breed, known for its work ethic and agility. They are often used as police and military dogs.",
    "food": "A high-protein diet with chicken, beef, or lamb, along with omega-3 fatty acids for joint health and coat shine.",
    "price": "₹75,000"
},
"Belgian_sheepdog": {
    "description": "The Belgian Sheepdog is an intelligent, hardworking breed known for its herding abilities. They are loyal and protective, making them excellent family pets and working dogs.",
    "food": "A high-protein diet with chicken or beef as the primary ingredients, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹70,000"
},
"Belgian_tervuren": {
    "description": "The Belgian Tervuren is a medium-sized, intelligent, and active breed, known for its herding abilities. They are loyal and make excellent family pets for active individuals.",
    "food": "A protein-rich diet with chicken or lamb, along with healthy fats for coat and joint health.",
    "price": "₹75,000"
},
"Bernese_mountain_dog": {
    "description": "The Bernese Mountain Dog is a large, calm, and affectionate breed. They are known for their strength and versatility, excelling as both working dogs and family pets.",
    "food": "A balanced diet with protein from chicken, lamb, or beef, along with vegetables and fruits for vitamins and fiber.",
    "price": "₹1,00,000"
},
"Bichon_frise": {
    "description": "The Bichon Frise is a small, cheerful, and friendly breed known for its curly coat. They are excellent companions and get along well with children and other pets.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and skin nourishment.",
    "price": "₹50,000"
},
"Black_and_tan_coonhound": {
    "description": "The Black and Tan Coonhound is a medium to large breed known for its tracking abilities and excellent scenting skills. They are friendly, loyal, and great for active families.",
    "food": "A high-protein diet with chicken, beef, or lamb, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹60,000"
},
"Black_russian_terrier": {
    "description": "The Black Russian Terrier is a large, powerful breed originally bred for military and police work. They are protective, loyal, and require consistent training.",
    "food": "A protein-rich diet with chicken or beef, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹1,25,000"
},
"Bloodhound": {
    "description": "The Bloodhound is a large, scent-driven breed known for its tracking abilities. They are friendly, loyal, and make great companions for active individuals and families.",
    "food": "A high-protein diet with lamb or chicken, along with vegetables for fiber and antioxidants.",
    "price": "₹70,000"
},
"Bluetick_coonhound": {
    "description": "The Bluetick Coonhound is a medium to large breed known for its excellent scenting and tracking abilities. They are energetic, loyal, and make great companions for active individuals.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and essential nutrients.",
    "price": "₹65,000"
},
"Border_collie": {
    "description": "The Border Collie is an intelligent and energetic breed, known for its herding skills and work ethic. They are highly trainable and excel in dog sports.",
    "food": "A high-protein diet with chicken or beef as the primary ingredients, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹60,000"
},
"Border_terrier": {
    "description": "The Border Terrier is a small, affectionate, and energetic breed. They are known for their bold personality and make excellent companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and essential vitamins.",
    "price": "₹35,000"
},
"Borzoi": {
    "description": "The Borzoi is a large, elegant breed known for its grace and speed. They are friendly and calm, making them great companions for families with a calm environment.",
    "food": "A protein-rich diet with chicken or lamb, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹90,000"
},
"Boston_terrier": {
    "description": "The Boston Terrier is a small, friendly, and energetic breed known for its tuxedo-like coat and charming personality. They make great companions for active individuals and families.",
    "food": "A balanced diet with protein from chicken or turkey, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹40,000"
},
"Bouvier_des_flandres": {
    "description": "The Bouvier des Flandres is a large, strong, and intelligent breed known for its herding and guarding abilities. They are loyal and protective, making them excellent family pets.",
    "food": "A high-protein diet with chicken, lamb, or beef, along with vegetables for fiber and essential nutrients.",
    "price": "₹85,000"
},
"Boxer": {
    "description": "The Boxer is a medium to large breed known for its playful, energetic, and protective nature. They are excellent family pets and are great with children.",
    "food": "A high-protein diet with chicken or beef as the primary ingredients, along with vegetables for fiber and antioxidants.",
    "price": "₹55,000"
},
"Boykin_spaniel": {
    "description": "The Boykin Spaniel is a medium-sized, energetic breed known for its hunting and retrieving skills. They are friendly, loyal, and make great companions for active families.",
    "food": "A protein-rich diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹60,000"
},
"Briard": {
    "description": "The Briard is a large, intelligent, and energetic breed, known for its herding abilities. They are loyal and protective, making them excellent family pets.",
    "food": "A high-protein diet with chicken or beef, along with vegetables for fiber and antioxidants.",
    "price": "₹90,000"
},
"Brittany": {
    "description": "The Brittany is a medium-sized, energetic breed known for its hunting and retrieving skills. They are friendly, loyal, and make excellent companions for active individuals.",
    "food": "A high-protein diet with chicken or turkey, along with vegetables for fiber and essential nutrients.",
    "price": "₹50,000"
},
"Brussels_griffon": {
    "description": "The Brussels Griffon is a small, affectionate breed known for its charming personality and distinctive appearance. They make excellent companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and vitamins.",
    "price": "₹40,000"
},
"Bull_terrier": {
    "description": "The Bull Terrier is a medium-sized, muscular breed known for its unique egg-shaped head. They are energetic, loyal, and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or beef, along with vegetables for fiber and antioxidants.",
    "price": "₹60,000"
},
"Bulldog": {
    "description": "The Bulldog is a medium-sized, muscular breed known for its wrinkled face and calm demeanor. They are affectionate, friendly, and make excellent companions for families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and vitamins.",
    "price": "₹50,000"
},
"Bullmastiff": {
    "description": "The Bullmastiff is a large, powerful breed known for its guarding abilities. They are loyal, protective, and make excellent companions for families with a calm environment.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹1,20,000"
},
"Cairn_terrier": {
    "description": "The Cairn Terrier is a small, energetic breed known for its lively personality and strong hunting instincts. They are friendly, loyal, and make great companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹30,000"
},
"Canaan_dog": {
    "description": "The Canaan Dog is a medium-sized breed known for its herding and guarding abilities. They are independent, intelligent, and make excellent companions for experienced dog owners.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and essential nutrients.",
    "price": "₹60,000"
},
"Cane_corso": {
    "description": "The Cane Corso is a large, powerful breed known for its protective and loyal nature. They are excellent guard dogs and make great companions for experienced owners.",
    "food": "A high-protein diet with beef, chicken, or lamb as the main ingredient, along with omega fatty acids for coat and joint health.",
    "price": "₹90,000"
},
"Cardigan_welsh_corgi": {
    "description": "The Cardigan Welsh Corgi is a small to medium-sized breed known for its long body and short legs. They are intelligent, loyal, and make excellent companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹40,000"
},
"Cavalier_king_charles_spaniel": {
    "description": "The Cavalier King Charles Spaniel is a small, affectionate breed known for its gentle nature and expressive eyes. They make excellent companions for families and individuals.",
    "food": "A high-quality protein diet with chicken or turkey, along with omega fatty acids for skin and coat health.",
    "price": "₹70,000"
},
"Chesapeake_bay_retriever": {
    "description": "The Chesapeake Bay Retriever is a medium to large breed known for its excellent swimming and retrieving abilities. They are intelligent, loyal, and make great companions for active families.",
    "food": "A protein-rich diet with chicken or lamb, along with omega-3 fatty acids for joint health and coat shine.",
    "price": "₹80,000"
},
"Chihuahua": {
    "description": "The Chihuahua is the smallest dog breed, known for its big personality and loyalty. They are energetic, confident, and make excellent companions for individuals and families.",
    "food": "A high-protein diet with chicken or turkey, along with healthy fats and vegetables for overall health.",
    "price": "₹25,000"
},
"Chinese_crested": {
    "description": "The Chinese Crested is a small breed known for its unique appearance, with hairless or partially hairless bodies and a distinctive crest of hair on the head. They are friendly and make great companions.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹50,000"
},
"Chinese_shar-pei": {
    "description": "The Chinese Shar-Pei is a medium-sized breed known for its wrinkled skin and unique ‘hippopotamus’ face. They are independent, loyal, and make excellent companions for experienced dog owners.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹65,000"
},
"Chow_chow": {
    "description": "The Chow Chow is a large, independent breed known for its lion-like mane and aloof personality. They are protective and make excellent companions for experienced owners.",
    "food": "A high-protein diet with chicken, lamb, or beef, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹80,000"
},
"Clumber_spaniel": {
    "description": "The Clumber Spaniel is a medium to large breed known for its hunting and retrieving abilities. They are calm, affectionate, and make excellent companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹55,000"
},
"Cocker_spaniel": {
    "description": "The Cocker Spaniel is a medium-sized breed known for its friendly nature and long, silky coat. They are energetic, affectionate, and make great companions for families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat and joint health.",
    "price": "₹60,000"
},
"Collie": {
    "description": "The Collie is a large, intelligent breed known for its herding abilities and gentle nature. They are loyal and make excellent family pets.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables and fruits for fiber and antioxidants.",
    "price": "₹70,000"
},
"Curly-coated_retriever": {
    "description": "The Curly-Coated Retriever is a medium to large breed known for its distinctive curly coat and excellent retrieving abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹75,000"
},
"Dachshund": {
    "description": "The Dachshund is a small breed known for its long body and short legs. They are playful, loyal, and make excellent companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or turkey, along with vegetables for fiber and antioxidants.",
    "price": "₹30,000"
},
"Dalmatian": {
    "description": "The Dalmatian is a medium-sized breed known for its distinctive black or liver-colored spots. They are energetic, intelligent, and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or beef, along with vegetables for fiber and essential nutrients.",
    "price": "₹55,000"
},
"Dandie_dinmont_terrier": {
    "description": "The Dandie Dinmont Terrier is a small breed known for its unique appearance and charming personality. They are intelligent, affectionate, and make excellent companions.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and vitamins.",
    "price": "₹45,000"
},
"Doberman_pinscher": {
    "description": "The Doberman Pinscher is a medium to large breed known for its intelligence, loyalty, and protective nature. They are excellent guard dogs and companions for experienced owners.",
    "food": "A high-protein diet with chicken, beef, or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹80,000"
},
"Dogue_de_bordeaux": {
    "description": "The Dogue de Bordeaux is a large, powerful breed known for its protective nature and loyalty. They are excellent guard dogs and make great companions for experienced owners.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,25,000"
},
"English_cocker_spaniel": {
    "description": "The English Cocker Spaniel is a medium-sized breed known for its friendly nature and long, silky coat. They are energetic, intelligent, and make great companions for families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹55,000"
},
"English_setter": {
    "description": "The English Setter is a medium to large breed known for its friendly and gentle nature. They are energetic and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹60,000"
},
"English_springer_spaniel": {
    "description": "The English Springer Spaniel is a medium-sized breed known for its friendly nature and excellent hunting abilities. They are energetic and make great companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹60,000"
},
"English_toy_spaniel": {
    "description": "The English Toy Spaniel is a small, affectionate breed known for its charming personality and distinctive appearance. They make excellent companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and vitamins.",
    "price": "₹50,000"
},
"Entlebucher_mountain_dog": {
    "description": "The Entlebucher Mountain Dog is a medium-sized breed known for its herding abilities and energetic nature. They are intelligent, loyal, and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹80,000"
},
"Field_spaniel": {
    "description": "The Field Spaniel is a medium-sized breed known for its friendly nature and excellent hunting abilities. They are energetic and make great companions for active families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for joint health and coat shine.",
    "price": "₹55,000"
},
"Finnish_spitz": {
    "description": "The Finnish Spitz is a medium-sized breed known for its fox-like appearance and energetic nature. They are intelligent, loyal, and make great companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹60,000"
},
"Flat-coated_retriever": {
    "description": "The Flat-Coated Retriever is a medium to large breed known for its friendly and outgoing personality. They are energetic, intelligent, and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega-3 fatty acids for joint health and a shiny coat.",
    "price": "₹75,000"
},
"French_bulldog": {
    "description": "The French Bulldog is a small breed known for its playful, affectionate nature and distinctive bat-like ears. They make great companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or turkey, along with vegetables for fiber and antioxidants.",
    "price": "₹55,000"
},
"German_pinscher": {
    "description": "The German Pinscher is a medium-sized breed known for its alertness, intelligence, and energetic nature. They are excellent companions for experienced dog owners.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹70,000"
},
"German_shepherd_dog": {
    "description": "The German Shepherd is a large, intelligent breed known for its loyalty and versatility. They excel in various roles, including police and military work, and make excellent family companions.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹85,000"
},
"German_shorthaired_pointer": {
    "description": "The German Shorthaired Pointer is a versatile and energetic breed known for its hunting and retrieving abilities. They are intelligent and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹80,000"
},
"German_wirehaired_pointer": {
    "description": "The German Wirehaired Pointer is a medium to large breed known for its excellent hunting and retrieving abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹85,000"
},
"Giant_schnauzer": {
    "description": "The Giant Schnauzer is a large breed known for its protective nature and loyalty. They are intelligent, energetic, and make excellent companions for experienced owners.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,00,000"
},
"Glen_of_imaal_terrier": {
    "description": "The Glen of Imaal Terrier is a small breed known for its friendly and calm nature. They are loyal and make excellent companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹50,000"
},
"Golden_retriever": {
    "description": "The Golden Retriever is a large, friendly breed known for its intelligence, loyalty, and excellent retrieving abilities. They are great family pets and companions.",
    "food": "A high-protein diet with chicken or lamb, along with omega-3 fatty acids for joint health and a shiny coat.",
    "price": "₹80,000"
},
"Gordon_setter": {
    "description": "The Gordon Setter is a large breed known for its hunting abilities and friendly nature. They are energetic and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹70,000"
},
"Great_dane": {
    "description": "The Great Dane is a giant breed known for its impressive size and gentle, friendly nature. They are affectionate and make great companions for families with enough space.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,50,000"
},
"Great_pyrenees": {
    "description": "The Great Pyrenees is a large, majestic breed known for its protective nature and excellent guarding abilities. They are calm, gentle, and make great companions for experienced owners.",
    "food": "A high-protein diet with chicken or lamb, along with omega-3 fatty acids for joint health and a shiny coat.",
    "price": "₹90,000"
},
"Greater_swiss_mountain_dog": {
    "description": "The Greater Swiss Mountain Dog is a large breed known for its strength, loyalty, and protective nature. They are excellent companions for experienced owners.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹85,000"
},
"Greyhound": {
    "description": "The Greyhound is a medium to large breed known for its speed and grace. They are calm, affectionate, and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹60,000"
},
"Havanese": {
    "description": "The Havanese is a small, friendly breed known for its affectionate nature and silky coat. They are energetic, intelligent, and make great companions for families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹50,000"
},
"Ibizan_hound": {
    "description": "The Ibizan Hound is a medium to large breed known for its agility, speed, and hunting abilities. They are intelligent, energetic, and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹75,000"
},
"Icelandic_sheepdog": {
    "description": "The Icelandic Sheepdog is a medium-sized breed known for its herding abilities and friendly nature. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹65,000"
},
"Irish_red_and_white_setter": {
    "description": "The Irish Red and White Setter is a medium to large breed known for its hunting abilities and friendly nature. They are energetic and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹70,000"
},
"Irish_setter": {
    "description": "The Irish Setter is a medium to large breed known for its energetic nature and striking red coat. They are friendly, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹75,000"
},
"Irish_terrier": {
    "description": "The Irish Terrier is a small to medium breed known for its energetic and confident nature. They are friendly, loyal, and make great companions for families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹50,000"
},
"Irish_water_spaniel": {
    "description": "The Irish Water Spaniel is a medium-sized breed known for its curly coat and excellent swimming abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for joint health and coat shine.",
    "price": "₹70,000"
},
"Irish_wolfhound": {
    "description": "The Irish Wolfhound is a giant breed known for its impressive size and gentle, friendly nature. They are calm, loyal, and make great companions for families with enough space.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,50,000"
},
"Italian_greyhound": {
    "description": "The Italian Greyhound is a small, elegant breed known for its grace and speed. They are affectionate, intelligent, and make excellent companions for individuals and families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and a shiny coat.",
    "price": "₹60,000"
},
"Japanese_chin": {
    "description": "The Japanese Chin is a small, elegant breed known for its charming personality and distinctive appearance. They are affectionate and make great companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹50,000"
},
"Keeshond": {
    "description": "The Keeshond is a medium-sized breed known for its fox-like appearance and friendly, outgoing nature. They are intelligent, energetic, and make great companions for families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹70,000"
},
"Kerry_blue_terrier": {
    "description": "The Kerry Blue Terrier is a medium-sized breed known for its distinctive blue coat and energetic nature. They are intelligent, loyal, and make excellent companions for active families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for joint health and coat shine.",
    "price": "₹75,000"
},
"Komondor": {
    "description": "The Komondor is a large, distinctive breed known for its long, corded coat. They are protective, loyal, and make excellent guard dogs for experienced owners.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,00,000"
},
"Kuvasz": {
    "description": "The Kuvasz is a large, protective breed known for its strength and loyalty. They are excellent guard dogs and make great companions for experienced owners.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,20,000"
},
"Labrador_retriever": {
    "description": "The Labrador Retriever is a medium to large breed known for its friendly, outgoing nature and excellent retrieving abilities. They are great family pets and companions.",
    "food": "A high-protein diet with chicken or lamb, along with omega-3 fatty acids for joint health and a shiny coat.",
    "price": "₹70,000"
},
"Lakeland_terrier": {
    "description": "The Lakeland Terrier is a small breed known for its energetic and confident nature. They are intelligent, loyal, and make excellent companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹50,000"
},
"Leonberger": {
    "description": "The Leonberger is a giant breed known for its impressive size and gentle, friendly nature. They are affectionate and make great companions for families with enough space.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,50,000"
},
"Lhasa_apso": {
    "description": "The Lhasa Apso is a small breed known for its long, flowing coat and independent nature. They are loyal, intelligent, and make excellent companions for families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹45,000"
},
"Lowchen": {
    "description": "The Löwchen is a small, cheerful breed known for its lion-like appearance and affectionate nature. They are intelligent, friendly, and make great companions for families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹60,000"
},
"Maltese": {
    "description": "The Maltese is a small breed known for its long, silky coat and affectionate personality. They are energetic, intelligent, and make great companions for individuals and families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹50,000"
},
"Manchester_terrier": {
    "description": "The Manchester Terrier is a small breed known for its energetic and confident nature. They are intelligent, loyal, and make excellent companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹40,000"
},
"Mastiff": {
    "description": "The Mastiff is a giant breed known for its impressive size and protective nature. They are gentle, loyal, and make excellent guard dogs and companions for experienced owners.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,50,000"
},
"Miniature_schnauzer": {
    "description": "The Miniature Schnauzer is a small breed known for its distinctive beard and eyebrows. They are energetic, intelligent, and make great companions for families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹45,000"
},
"Neapolitan_mastiff": {
    "description": "The Neapolitan Mastiff is a giant breed known for its massive size and wrinkled skin. They are protective, loyal, and make excellent guard dogs for experienced owners.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,25,000"
},
"Newfoundland": {
    "description": "The Newfoundland is a giant breed known for its impressive size and gentle, friendly nature. They are excellent swimmers and make great companions for families with enough space.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,00,000"
},
"Norfolk_terrier": {
    "description": "The Norfolk Terrier is a small breed known for its energetic and confident nature. They are intelligent, loyal, and make excellent companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹50,000"
},
"Norwegian_buhund": {
    "description": "The Norwegian Buhund is a medium-sized breed known for its herding abilities and energetic nature. They are intelligent, loyal, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹60,000"
},
"Norwegian_elkhound": {
    "description": "The Norwegian Elkhound is a medium to large breed known for its hunting and guarding abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹70,000"
},
"Norwegian_lundehund": {
    "description": "The Norwegian Lundehund is a small, unique breed known for its agility and ability to climb cliffs. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹75,000"
},
"Norwich_terrier": {
    "description": "The Norwich Terrier is a small, energetic breed known for its lively personality and excellent hunting instincts. They are intelligent, friendly, and make great companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹50,000"
},
"Nova_scotia_duck_tolling_retriever": {
    "description": "The Nova Scotia Duck Tolling Retriever is a medium-sized breed known for its retrieving abilities and energetic nature. They are intelligent, friendly, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹80,000"
},
"Old_english_sheepdog": {
    "description": "The Old English Sheepdog is a large breed known for its shaggy coat and calm, friendly nature. They are intelligent, loyal, and make great family companions.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹85,000"
},
"Otterhound": {
    "description": "The Otterhound is a large breed known for its excellent scenting abilities and energetic nature. They are intelligent, friendly, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹80,000"
},
"Papillon": {
    "description": "The Papillon is a small, elegant breed known for its large ears and friendly, energetic personality. They are intelligent, affectionate, and make great companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹40,000"
},
"Parson_russell_terrier": {
    "description": "The Parson Russell Terrier is a small, energetic breed known for its excellent hunting instincts and lively personality. They are intelligent, confident, and make great companions for active families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for joint health and coat shine.",
    "price": "₹50,000"
},
"Pekingese": {
    "description": "The Pekingese is a small breed known for its lion-like appearance and affectionate nature. They are calm, loyal, and make great companions for individuals and families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹45,000"
},
"Pembroke_welsh_corgi": {
    "description": "The Pembroke Welsh Corgi is a small breed known for its short legs and energetic, friendly nature. They are intelligent, loyal, and make great companions for families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹60,000"
},
"Petit_basset_griffon_vendeen": {
    "description": "The Petit Basset Griffon Vendeen is a small breed known for its lively personality and excellent scenting abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹55,000"
},
"Pharaoh_hound": {
    "description": "The Pharaoh Hound is a medium-sized breed known for its elegant appearance and hunting abilities. They are intelligent, energetic, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹85,000"
},
"Plott": {
    "description": "The Plott is a medium to large breed known for its excellent hunting abilities and energetic nature. They are intelligent, loyal, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹75,000"
},
"Pointer": {
    "description": "The Pointer is a medium to large breed known for its excellent hunting and pointing abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹70,000"
},
"Pomeranian": {
    "description": "The Pomeranian is a small breed known for its fluffy coat and lively personality. They are energetic, intelligent, and make great companions for individuals and families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹50,000"
},
"Poodle": {
    "description": "The Poodle is a medium to large breed known for its intelligence, hypoallergenic coat, and friendly nature. They are energetic, versatile, and make great companions for families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹80,000"
},
"Portuguese_water_dog": {
    "description": "The Portuguese Water Dog is a medium to large breed known for its excellent swimming abilities and energetic nature. They are intelligent, loyal, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹85,000"
},
"Saint_bernard": {
    "description": "The Saint Bernard is a giant breed known for its impressive size and gentle, friendly nature. They are calm, loyal, and make great companions for families with enough space.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹1,50,000"
},
"Silky_terrier": {
    "description": "The Silky Terrier is a small breed known for its silky coat and energetic personality. They are intelligent, confident, and make great companions for individuals and families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹50,000"
},
"Smooth_fox_terrier": {
    "description": "The Smooth Fox Terrier is a small breed known for its energetic and confident nature. They are intelligent, loyal, and make excellent companions for active families.",
    "food": "A balanced diet with protein from chicken or lamb, along with vegetables for fiber and antioxidants.",
    "price": "₹45,000"
},
"Tibetan_mastiff": {
    "description": "The Tibetan Mastiff is a giant breed known for its impressive size and protective nature. They are loyal, intelligent, and make great guard dogs for experienced owners.",
    "food": "A high-protein diet with chicken or beef, along with omega fatty acids for joint health and coat shine.",
    "price": "₹2,00,000"
},
"Welsh_springer_spaniel": {
    "description": "The Welsh Springer Spaniel is a medium-sized breed known for its friendly nature and excellent retrieving abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹70,000"
},
"Wirehaired_pointing_griffon": {
    "description": "The Wirehaired Pointing Griffon is a medium to large breed known for its excellent hunting and pointing abilities. They are energetic, intelligent, and make great companions for active families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for joint health and coat shine.",
    "price": "₹80,000"
},
"Xoloitzcuintli": {
    "description": "The Xoloitzcuintli, also known as the Mexican Hairless Dog, is a small to medium breed known for its distinctive appearance and calm, affectionate nature. They are intelligent, loyal, and make great companions for families.",
    "food": "A high-protein diet with chicken or lamb, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹60,000"
},
"Yorkshire_terrier": {
    "description": "The Yorkshire Terrier is a small breed known for its silky coat and energetic personality. They are intelligent, confident, and make great companions for individuals and families.",
    "food": "A high-protein diet with chicken or turkey, along with omega fatty acids for coat health and joint mobility.",
    "price": "₹45,000"
}

}

# Function to predict the breed
def prediction(file_path):
    if face_detector(file_path):
        breed = InceptionV3_predict_breed(file_path)
        details = dog_breed_characteristics.get(breed, {"description": "Characteristics not available", "food": "N/A", "price": "N/A"})
        return breed, details
    elif dog_detector(file_path):
        breed = InceptionV3_predict_breed(file_path)
        details = dog_breed_characteristics.get(breed, {"description": "Characteristics not available", "food": "N/A", "price": "N/A"})
        return breed, details
    else:
        return None, {"description": "Did not detect any dog or human face in the picture.", "food": "N/A", "price": "N/A"}

# Utility functions for detection
def face_detector(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray)
    return len(faces) > 0

def path_to_tensor(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    return np.expand_dims(x, axis=0)

def extract_InceptionV3_features(img_path):
    from keras.applications.inception_v3 import InceptionV3
    model = InceptionV3(weights='imagenet', include_top=False)
    tensor = preprocess_input(path_to_tensor(img_path))
    return model.predict(tensor)

def InceptionV3_predict_breed(img_path):
    bottleneck_feature = extract_InceptionV3_features(img_path)
    predicted_vector = InceptionV3_model.predict(bottleneck_feature)
    breed_name = DOG_NAMES[np.argmax(predicted_vector)]
    return breed_name

def dog_detector(img_path):
    return True  # Implement actual dog detection logic later

# Streamlit app layout and design
st.markdown("""
    <style>
        body {
            background-image: url('https://i.imgur.com/O4BGaKY.jpg');
            background-size: cover;
            font-family: 'Roboto', sans-serif;
        }
        .header {
            color: #ff4500;
            font-size: 48px;
            font-weight: bold;
            text-align: center;
            margin-top: 20px;
        }
        .dog-info {
            background-color: rgba(255, 255, 255, 0.8);
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }
        .sidebar-gallery img {
            border-radius: 10px;
            margin-bottom: 10px;
            max-width: 100%;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="header">🐾 Dog Breed Identification and Information 🐾</h1>', unsafe_allow_html=True)

# Sidebar: Dog Gallery
st.sidebar.header("Dog Gallery")
dog_images = ["C:/Users/shashank/Downloads/wimg8.jpeg", "C:/Users/shashank/Downloads/wimg6.jpeg", "C:/Users/shashank/Downloads/wimg7.jpeg", "C:/Users/shashank/Downloads/wimg2.png", "C:/Users/shashank/Downloads/wimg3.jpeg", "C:/Users/shashank/Downloads/wimg4.jpeg", "C:/Users/shashank/Downloads/wimg5.jpeg", "C:/Users/shashank/Downloads/wimg1.png"]  
for img_file in dog_images:
    if os.path.exists(img_file):
        st.sidebar.image(Image.open(img_file), use_container_width=True)

# Main Section
st.write("Welcome! Upload an image to identify the dog breed and learn more about it.")
uploaded_file = st.file_uploader("Upload your dog's photo 🐶", type=["jpg", "jpeg", "png"])

if uploaded_file:
    with open("temp.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
    breed, details = prediction("temp.jpg")

    if breed:
        st.markdown(f'''
<div class="dog-info">
    <h3 style="color: red;">{breed}</h3>
    <p><strong>Description:</strong> {details["description"]}</p>
    <p><strong>Recommended Food:</strong> {details["food"]}</p>
    <p><strong>Estimated Price:</strong> {details["price"]}</p>
</div>
''', unsafe_allow_html=True)

    else:
        st.write("No dog or human face detected in the image.")
