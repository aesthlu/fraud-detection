from pyspark.sql import SparkSession


def get_spark(app_name: str = "fraud-detection") -> SparkSession:
    """Session Spark locale : un seul processus, qui utilise tous les cœurs du Mac.

    Sur un cluster, seule cette fonction changerait (master = adresse du cluster) ;
    le code des couches bronze/silver/gold resterait identique.
    """
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")  # local, autant de threads que de cœurs
        .config("spark.sql.session.timeZone", "UTC")  # dates identiques sur toutes les machines
        .config("spark.sql.shuffle.partitions", "8")  # 200 par défaut : bien trop pour 144 Mo
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
