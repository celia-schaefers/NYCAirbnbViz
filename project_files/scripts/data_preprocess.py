import numpy as np
import pandas as pd

borough_codes = {1: 'Manhattan', 2: 'Bronx', 3: 'Brooklyn', 4: 'Queens', 5: 'Staten Island'}
facility_labels = {3: 'Cultural', 4: 'Recreational', 12: 'Island', 13: 'Landmark'}

# (facility type, subtype) pairs from CommonPlace selected as tourist attractions
subtype_labels = {
    (3, 1): 'Cultural Center', (3, 2): 'Library',
    (3, 3): 'Theater/Concert Hall', (3, 4): 'Museum', (3, 5): 'Other Cultural',
    (4, 1): 'Park', (4, 2): 'Amusement Park',
    (4, 4): 'Beach', (4, 5): 'Botanical Garden', (4, 6): 'Zoo',
    (12, 1): 'Island',
    (13, 1): 'Official Landmark', (13, 2): 'Point of Interest',
}

# Airbnb listings
listing_cols = ['id', 'name', 'host_id', 'host_name', 'host_is_superhost',
                'neighbourhood_cleansed', 'neighbourhood_group_cleansed', 'latitude', 'longitude',
                'property_type', 'room_type', 'accommodates', 'bedrooms', 'beds', 'bathrooms_text',
                'price', 'minimum_nights', 'maximum_nights', 'has_availability', 'availability_365',
                'number_of_reviews', 'number_of_reviews_ltm', 'first_review', 'last_review',
                'review_scores_rating', 'review_scores_location', 'review_scores_value',
                'calculated_host_listings_count', 'reviews_per_month']
listings = pd.read_csv('raw_data/RAW_AirBnB_listings.csv.gz', usecols = listing_cols)
listings = listings.rename(columns = {'neighbourhood_cleansed': 'neighbourhood', 'neighbourhood_group_cleansed': 'borough'})

# price looks like '$1,234.00'
listings['price'] = listings['price'].replace(r'[$,]', '', regex = True).astype(float)

# bathrooms_text looks like '1.5 shared baths' or 'Half-bath'
listings['bathrooms'] = listings['bathrooms_text'].str.extract(r'([\d.]+)', expand = False).astype(float)
listings.loc[listings['bathrooms_text'].str.contains('half', case = False, na = False), 'bathrooms'] = 0.5
listings = listings.drop(columns = ['bathrooms_text'])

for col in ['host_is_superhost', 'has_availability']:
    listings[col] = listings[col].map({'t': True, 'f': False})
for col in ['first_review', 'last_review']:
    listings[col] = pd.to_datetime(listings[col])

listings = listings.dropna(subset = ['price'])
listings.to_csv('clean_data/listings_clean.csv', index = False)

# Points of interest
poi = pd.read_csv('raw_data/RAW_CommonPlace.csv', low_memory = False)
poi['subtype_label'] = poi.apply(lambda r: subtype_labels.get((r['FACILITY TYPE'], r['FACILITY DOMAINS'])), axis = 1)
poi = poi.dropna(subset = ['subtype_label'])

# the_geom looks like 'POINT (lon lat)'
coords = poi['the_geom'].str.extract(r'POINT \((\S+) (\S+)\)').astype(float)

pois = pd.DataFrame({
    'poi_name': poi['FEATURE NAME'],
    'facility_type': poi['FACILITY TYPE'],
    'facility_subtype': poi['FACILITY DOMAINS'],
    'latitude': coords[1],
    'longitude': coords[0],
    'borough': poi['BOROUGH CODE'].map(borough_codes),
    'facility_label': poi['FACILITY TYPE'].map(facility_labels),
    'subtype_label': poi['subtype_label'],
})
pois.to_csv('clean_data/poi_tourist.csv', index = False)

# Distance from each listing to nearby POIs (haversine formula)
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

categories = {cat.lower(): (pois['facility_label'] == cat).values for cat in pois['facility_label'].unique()}

rows = []
for lat, lon in zip(listings['latitude'], listings['longitude']):
    dists = haversine(lat, lon, pois['latitude'].values, pois['longitude'].values)
    row = {'nearest_poi_km': dists.min(), 'poi_count_1km': (dists <= 1).sum(), 'poi_count_2km': (dists <= 2).sum()}
    for cat, mask in categories.items():
        row['nearest_' + cat + '_km'] = dists[mask].min()
        row[cat + '_count_1km'] = (dists[mask] <= 1).sum()
    rows.append(row)

merged = pd.concat([listings, pd.DataFrame(rows, index = listings.index)], axis = 1)
merged.to_csv('clean_data/listings_with_poi.csv', index = False)
