# Travel Package Reservation Prediction

## 1. Problem Statement
A travel and tourism company markets holiday packages (`Basic`, `Standard`, `Deluxe`, `Super Deluxe`, `King`) to potential customers through sales pitches. The goal is to build a **binary classification prediction system** that predicts whether a customer will **reserve a travel package or not** (`ProdTaken`: `1` = Reserved, `0` = Not Reserved).

By identifying high-probability leads in advance, the sales and marketing teams can:
- Focus follow-up efforts on customers most likely to convert.
- Recommend the most suitable package tier for each customer.
- Improve overall conversion rates and reduce wasted sales outreach.

---

## 2. Attributes Used for Prediction

### Customer Demographics & Profile
- **`Age`**: Age of the customer.
- **`Occupation`**: Customer's occupation (`salaried`, `small_business`, `large_business`, `free_lancer`).
- **`Designation`**: Job title/level of the customer (`executive`, `manager`, `senior_manager`, `avp`, `vp`).
- **`MonthlyIncome`**: Customer's monthly income.
- **`IsMarried`**: Whether the customer is married (`1` = Married, `0` = Otherwise).
- **`Passport`**: Whether the customer holds a valid passport (`1` = Yes, `0` = No).
- **`OwnCar`**: Whether the customer owns a car (`1` = Yes, `0` = No).
- **`CityTier`**: Tier of the city where the customer resides (`1`, `2`, or `3`).

### Travel Behavior & Preferences
- **`NumberOfTrips`**: Average number of trips the customer takes per year.
- **`NumberOfPersonVisiting`**: Total number of people accompanying the customer on the trip.
- **`NumberOfChildrenVisiting`**: Number of children (under age 5) accompanying the customer.
- **`PreferredPropertyStar`**: Preferred hotel star rating (`3`, `4`, or `5`).

### Sales Interaction & Pitch Details
- **`IsSelfEnquiry`**: How the customer was contacted (`1` = Self Enquiry, `0` = Company Invited).
- **`ProductPitched`**: Tier of the travel package pitched (`1` = Basic, `2` = Standard, `3` = Deluxe, `4` = Super Deluxe, `5` = King).
- **`DurationOfPitch`**: Duration of the sales pitch in minutes.
- **`NumberOfFollowups`**: Total number of follow-up contacts made after the sales pitch.
- **`PitchSatisfactionScore`**: Customer's satisfaction rating with the sales pitch (`1` to `5`).

---

## 3. Target Variable (Output)
- **`ProdTaken`**: Binary target indicating whether the customer reserved the travel package (`1` = Yes, `0` = No).
