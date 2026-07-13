from flask import Flask
from config import Config
from extensions import db, bcrypt, login_manager

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(Config)

    db.init_app(app)
    bcrypt.init_app(app)
    login_manager.init_app(app)

    # Import and register blueprints
    from routes.main import main
    from routes.auth import auth
    from routes.tool import tool

    app.register_blueprint(main)
    app.register_blueprint(auth)
    app.register_blueprint(tool)

    with app.app_context():
        db.create_all()

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5001)
