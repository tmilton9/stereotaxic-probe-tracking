# ArUco 256 Custom Marker Set

- 256 IDs: 0–255.
- Custom 6x6 payload grid with one-cell black border.
- Fixed generation seed: 20261223.
- Minimum rotational Hamming distance measured across this generated set: 11.
- Theoretical correction capacity from that distance: 5 bit errors.
- Generated with OpenCV 4.13.0.
- Printable PDF: 16 pages, 16 markers per page, nominal 20 mm outer square.
- Individual 1000 x 1000 PNGs and OpenCV YAML dictionary included.

## Printing
Print at 100% / actual size; disable fit-to-page. Each black outer square is nominally 20 mm. Verify the 50 mm scale bar and measure marker squares with calipers. Use matte, flat, high-contrast printing.

## Validation
This is a generated codebook and printable prototype, not proof of reliable detection at 10 ft or submillimeter pose accuracy. Sensor resolution and telephoto lens alone do not establish range; focal length, sensor dimensions, pixel pitch, focus, exposure, aperture, lighting, viewing angle, motion blur, and image processing matter. Calibrate each camera/lens/focus configuration and validate the complete optical chain on a measured phantom.
