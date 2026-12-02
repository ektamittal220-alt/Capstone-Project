## Data Dictionary

### `orders.csv`

| Column | Meaning |
|    ---     |       ---|
| `order_id` | Unique identifier for each order. |
| `customer_id` | Identifier of the customer who placed the order; joins to `customers.csv`. |
| `restaurant_id` | Identifier of the restaurant from which the order was placed; joins to `restaurants.csv`. |
| `order_ts` | Order timestamp, stored as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`. |
| `city` | City where the order was placed; contains inconsistent capitalisation, extra spaces, and the spelling variant `Bangalore`. |
| `items` | Number of items in the order. |
| `order_value_inr` | Total order value in Indian Rupees; some values are stored as text, such as `INR 1,240`. |
| `distance_km` | Distance in kilometres between the restaurant and the customer. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Number of orders already assigned to the rider. |
| `weather` | Weather condition: `clear`, `rain`, `heavy_rain`, or `NA`. |
| `payment_mode` | Payment method used for the order. |
| `promo_used` | Indicator showing whether a promotion was used: `0` for no and `1` for yes. |
| `delivery_time_min` | Actual delivery time in minutes; target variable for the delivery-time (ETA) regression model in Part B, Stage 1. |
| `cancelled` | Indicator showing whether the order was cancelled: `0` for not cancelled and `1` for cancelled; target variable for the cancellation-risk classifier in Part B, Stage 2. |
| `refund_issued` | Indicator showing whether a refund was issued: `0` for no and `1` for yes;     recorded after the order outcome and must not be used as a model feature because it leaks outcome information. |
