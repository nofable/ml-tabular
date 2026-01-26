From EDA analysis of the categorical nominal features, these is the cardinality across training and test data:

| Feature       | Cardinality |
| ------------- | ----------- |
| Neighborhood  | 25          |
| Exterior2nd   | 15          |
| Exterior1st   | 13          |
| SaleType      | 9           |
| Condition1    | 9           |
| HouseStyle    | 7           |
| GarageType    | 6           |
| RoofStyle     | 6           |
| SaleCondition | 6           |
| Foundation    | 6           |
| BldgType      | 5           |
| LotConfig     | 5           |
| Condition2    | 5           |
| MSZoning      | 5           |
| RoofMatl      | 4           |
| Electrical    | 4           |
| Fence         | 4           |
| LandContour   | 4           |
| LotShape      | 4           |
| Heating       | 4           |
| MiscFeature   | 3           |
| MasVnrType    | 3           |
| Alley         | 2           |
| CentralAir    | 2           |
| Street        | 2           |

Before deciding which features to one-hot encode, I want to explore the correlation of these features with the target and with each other.

#### Heuristic
| Cardinality | Target Correlation | Feature-Feature Correlation | Strategy      |
| ----------- | ------------------ | --------------------------- | ------------- |
| Low         | Low                | Low                         | Drop          |
| Low         | Low                | High                        | Group         |
| Low         | High               | Low                         | OHE           |
| Low         | High               | High                        | OHE           |
| High        | Low                | Low                         | Drop          |
| High        | Low                | High                        | Group         |
| High        | High               | Low                         | Target Encode |
| High        | High               | High                        | Target Encode |
