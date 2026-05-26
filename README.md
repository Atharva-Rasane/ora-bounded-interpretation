"# ora-bounded-interpretation" 
"# ora-bounded-interpretation" 

## Large experiment files

The large experiment files are stored as split zip parts:

`large_json_experiment/large_experiment_files.zip.part01`, `.part02`, etc.

To rebuild and unzip them on Windows Command Prompt:

```bat
copy /b large_json_experiment\large_experiment_files.zip.part* large_json_experiment\large_experiment_files.zip
powershell -Command "Expand-Archive -Path large_json_experiment/large_experiment_files.zip -DestinationPath . -Force"