import json
import pandas as pd

listings = pd.read_csv('clean_data/listings_with_poi.csv', low_memory = False)
pois = pd.read_csv('clean_data/poi_tourist.csv')
shapes = json.load(open('raw_data/RAW_neighbourhoods.geojson', encoding = 'utf-8'))

# Median price and number of listings for each neighborhood and room type
rooms = ['Entire home/apt', 'Private room']
table = listings[listings['room_type'].isin(rooms)].groupby(['neighbourhood', 'room_type'])['price'].agg(['median', 'count'])

# Copy each neighborhood shape once per room type and add the price
features = []
for room in rooms:
    for feature in shapes['features']:
        name = feature['properties']['neighbourhood']
        if (name, room) in table.index:
            price = table.loc[(name, room), 'median']
            count = int(table.loc[(name, room), 'count'])
        else:
            price = None
            count = 0
        properties = {'neighbourhood': name, 'borough': feature['properties']['neighbourhood_group'], 'room_type': room, 'median_price': price, 'listings': count, 'map_key': 'NYC'}
        features.append({'type': 'Feature', 'properties': properties, 'geometry': feature['geometry']})
json.dump({'type': 'FeatureCollection', 'features': features}, open('clean_data/map_neighborhood_prices.geojson', 'w', encoding = 'utf-8'))

# Attractions
attractions = pois[['poi_name', 'facility_label', 'subtype_label', 'latitude', 'longitude']].copy()
attractions.columns = ['name', 'category', 'type', 'latitude', 'longitude']
attractions['name'] = attractions['name'].str.title()
attractions['category'] = attractions['category'].replace({'Cultural': 'Cultural sites', 'Landmark': 'Landmarks', 'Recreational': 'Parks & recreation', 'Island': 'Islands'})
attractions['map_key'] = 'NYC'
attractions.to_csv('clean_data/map_attractions.csv', index = False)
