# Star List Set

| Title | JSON Field | Type | Unit | Description | Examples |
| --- | --- | --- | --- | --- | --- |
| Starlist Schema Version | schema_version | str | none | The version of this schema that the file was written against, assigned by AAVSO | "1.0.0" |
| Star List Set | star_lists | list[StarList] | none | List of star lists; at most 1000, a sanity ceiling. | [] |





# Star List

| Title | JSON Field | Type | Unit | Description | Examples |
| --- | --- | --- | --- | --- | --- |
| Observation Start Time | obs_time | str | None | UTC time at start of observation as an ISO 8601 date and time, `YYYY-MM-DDTHH:MM:SS` with an optional fraction of up to 6 digits and an optional `Z` or `+00:00` (a space may replace the `T`), such as 2021-06-15T03:45:00 or 2021-06-15T03:45:00Z. No other offset is allowed: the time is UTC with or without the `Z` or `+00:00`. The pattern checks the form only: it also matches a date that does not exist, such as February 30, and year 0000, which some date libraries cannot read, so software that reads the file must check the date itself | "2021-06-15T03:45:00" |
| Site Latitude | site_lat | float | degree | Latitude of the observing site, positive north | -41.56896 |
| Site Longitude | site_lon | float | degree | Longitude of the observing site, positive east | -71.23841 |
| Site Elevation | site_elev | float | meter | Observer's elevation above mean sea level, from -500 to 9000, a sanity range | 211.0 |
| Observer Code | observer | str | none | AAVSO observer code: 2 to 7 uppercase letters, as issued by AAVSO | "MMU" |
| Filter | filter | AAVSOFilters | none | Filter used for the observation, from https://www.aavso.org/filters | "TG" |
| Blocking Filter | block_filter | str | none | Name of blocking filter used on telescope | "UV+IR" |
| Exposure Time | exposure | float | second | Effective duration of exposure, greater than 0 | 30.0 |
| Telescope Manufacturer | tel_manufac | str | none | Name of the telescope manufacturer, not empty | "Celestron" |
| Image Width | width | int | pixel | Width of the image in pixels | 2048 |
| Image Height | height | int | pixel | Height of the image in pixels | 1024 |
| Number of images | stack | int \| None | none | Number of images stacked to create this image, 1 or more. None if not applicable. | 3 |
| Telescope Model | tel_model | str | none | Model of the telescope, not empty | "Origin 1" |
| Telescope Firmware | tel_firmware | str | none | Firmware version of the telescope | "20240817.01" |
| A/D Converter Bit Depth | adc_depth | int | bit | Bit depth of the analog-to-digital converter | 14 |
| Largest Usable ADU Value | largest_usable_adu_value | int | adu | Largest usable pixel value in adu, greater than 0, in the pixel values the counts in this star list were measured from | 41000 |
| System gain | egain | float | e-/adu | Gain in e-/adu of the pixel values the counts in this star list were measured from, greater than 0 | 1.2 |
| Bias Level | bias | float \| None | adu | Bias (offset) level of this frame in adu: the value `bkgd_count` would hold with no photon arrivals and no dark current, in the pixel values the counts in this star list were measured from. For a frame the vendor has dark-subtracted and then offset to keep pixel values positive, this is that fixed offset. For a raw frame with no dark, flat or bias correction, it is the mean level of a bias frame. It is 0 if the bias or offset has already been subtracted from the pixel values. For a star list measured on a stacked image it is the level in that image: the sum of the per-frame offsets for a summed stack, the per-frame offset for a mean or median stack. None if not available. | 1000.0 |
| Typical FWHM | fwhm | float | pixel | Typical full width at half maximum of the stars in this image | 3.5 |
| Coordinate Reference Frame | refframe | str | none | Reference frame of the star coordinates `ra` and `dec`; must be `ICRS`, the only frame accepted | "ICRS" |
| Photometry Software | photometry_software | list[str] | none | Software used to produce this photometry, one entry per package, each written as `<name> <version>`. Files upgraded from a schema version before 0.3.0 carry `["unknown"]`; at most 100 entries, a sanity ceiling. | ["bandaid 1.2.3", "browser-photometry 4.5.6"] |
| Absolute Focus Position | absolute_focus | float \| None | none | Absolute focus position of the telescope, in the focuser's native units (typically motor steps), comparable only between images from the same telescope model. None if not available. | 1823.0 |
| Star Items | staritems | list[StarItem] | none | List of stars detected in the image | [] |





# Star Item

| Title | JSON Field | Type | Unit | Description | Examples |
| --- | --- | --- | --- | --- | --- |
| X-coordinate | x | float | pixel | X-coordinate of the star center (in pixel coordinates), with 0 at the center of the first pixel. The star must lie within the image and `x` may not be negative, so `x` is from 0 to the star list's `width` minus 0.5; the schema itself can only check that it is from 0 to 32767, the largest `width` allowed | 1206.78 |
| Y-coordinate | y | float | pixel | Y-coordinate of the star center (in pixel coordinates), with 0 at the center of the first pixel. The star must lie within the image and `y` may not be negative, so `y` is from 0 to the star list's `height` minus 0.5; the schema itself can only check that it is from 0 to 32767, the largest `height` allowed | 620.1 |
| Right Ascension | ra | float | degree | Right Ascension of the star (in decimal degrees), in the ICRS reference frame | 212.56789 |
| Declination | dec | float | degree | Declination of the star (in decimal degrees), in the ICRS reference frame | -12.12345 |
| Star Count | tot_count | float | adu | Total integrated counts of the star, background-subtracted | 156700.4 |
| Count Error | count_err | float | adu | Error in the total integrated counts of the star, greater than 0 | 15300.1 |
| Background counts | bkgd_count | float | adu | Background count level per pixel in the vicinity of the star | 1209.45 |
| Peak Counts | peak_count | float | adu | Largest single-pixel value, before background or bias subtraction, among the pixels that contribute to this star list's `tot_count`, in the same pixel values as `largest_usable_adu_value` | 31454.963 |
| Star FWHM | fwhm | float \| None | pixel | Full width at half maximum of this star's image, as opposed to the typical value for the whole image in the star list's `fwhm`. None if not available. | 3.4 |
