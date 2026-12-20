
def next_birthday(date, birthdays):
    '''
    Find the next birthday after the given date.

    @param:
    date - a tuple of two integers specifying (month, day)
    birthdays - a dict mapping from date tuples to lists of names, for example,
      birthdays[(1,10)] = list of all people with birthdays on January 10.

    @return:
    birthday - the next day, after given date, on which somebody has a birthday
    list_of_names - list of all people with birthdays on that date
    '''
    if not birthdays:
        raise ValueError("birthdays must contain at least one date")

    # Month/day tuples sort in calendar order. Wrap to next year if needed.
    upcoming = (day for day in birthdays if day > date)
    birthday = min(upcoming, default=min(birthdays))
    return birthday, birthdays[birthday]
