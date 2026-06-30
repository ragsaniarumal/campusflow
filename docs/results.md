# Results

The deterministic semester demo compares a seasonal baseline with two random-forest models.

The **context + recent crowd** model performs best because campus crowds have strong short-term persistence: knowing what a location looked like 30–90 minutes ago adds information beyond timetable, weekday, rain, exams and events.

The held-out period also reveals where the model is weakest. Campus-event periods are harder than routine days because they create abrupt changes that are only partly represented by the coarse event-intensity feature.

This is useful rather than inconvenient: the project is meant to show how a forecasting model behaves under unusual campus conditions, not only its average error.
